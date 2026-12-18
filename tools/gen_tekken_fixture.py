# Build tests/fixtures/tekken-tokenizer.gguf, a small tokenizer-only GGUF for the NemoChonk Nano tests, from the
# tokenizer metadata of a NemoChonk Nano GGUF (Mistral's tekken vocabulary, `tokenizer.ggml.pre = tekken-num3`).
#
# Usage: python -I tools/gen_tekken_fixture.py <nemochonk.gguf> > tests/fixtures/tekken-tokenizer.gguf
#
# Kept: the 1000 control tokens and the 256 byte tokens at their real ids (0 to 1255), then every other token whose
# byte-level text occurs inside a string literal of the tests in src/nemochonk/chat.rs, in vocabulary order but
# renumbered from 1256, and the merges among the kept tokens in their order. Every token BPE builds on the way to a
# piece is a substring of that piece, so the tests' strings tokenize to the same pieces as with the full vocabulary
# (the ids of the ordinary tokens differ). Only tokenizer keys are written; no tensors.
import re
import struct
import sys

SRC = "src/nemochonk/chat.rs"


def read_meta(path):
    f = open(path, "rb").read()
    p = 0

    def rd(fmt):
        nonlocal p
        v = struct.unpack_from("<" + fmt, f, p)[0]
        p += struct.calcsize("<" + fmt)
        return v

    def rs():
        nonlocal p
        n = rd("Q")
        s = f[p:p + n].decode("utf-8")
        p += n
        return s

    scal = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}

    def rv(t):
        if t == 8:
            return rs()
        if t == 9:
            et, n = rd("I"), rd("Q")
            return [rv(et) for _ in range(n)]
        return rd(scal[t])

    assert f[:4] == b"GGUF", "not a GGUF file"
    p = 4
    rd("I")
    rd("Q")
    meta = {}
    for _ in range(rd("Q")):
        k = rs()
        meta[k] = rv(rd("I"))
    return meta


def literals(src):
    """The string literals of the `mod tests` part of a Rust file: "..." and r"...", r#"..."#."""
    s = src[src.index("mod tests"):]
    out = []
    for m in re.finditer(r'r(#*)"(.*?)"\1|"((?:[^"\\]|\\.)*)"', s, re.S):
        if m.group(2) is not None:
            out.append(m.group(2))
            continue
        t = m.group(3)
        t = re.sub(r"\\u\{([0-9a-fA-F]+)\}", lambda x: chr(int(x.group(1), 16)), t)
        t = re.sub(r'\\(.)', lambda x: {"n": "\n", "t": "\t", "r": "\r", "0": "\0"}.get(x.group(1), x.group(1)), t)
        out.append(t)
    return out


def byte_level(text):
    """GPT-2's byte-to-unicode map over the UTF-8 bytes of `text`."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    m = dict(zip(bs, map(chr, cs)))
    return "".join(m[b] for b in text.encode("utf-8"))


def main():
    meta = read_meta(sys.argv[1])
    assert meta["tokenizer.ggml.pre"] == "tekken-num3", "not a tekken vocabulary"
    tokens, types = meta["tokenizer.ggml.tokens"], meta["tokenizer.ggml.token_type"]
    fixed = 1256
    assert all(t == 3 for t in types[:1000]) and all(t == 1 for t in types[1000:]), "unexpected token types"
    texts = [byte_level(t) for t in literals(open(SRC, encoding="utf-8").read())]
    longest = max(len(t) for t in tokens[fixed:])
    subs = set()
    for t in texts:
        for i in range(len(t)):
            for j in range(i + 1, min(len(t), i + longest) + 1):
                subs.add(t[i:j])
    keep = list(range(fixed)) + [i for i in range(fixed, len(tokens)) if tokens[i] in subs]
    kept = [tokens[i] for i in keep]
    have = set(kept)
    merges = [m for m in meta["tokenizer.ggml.merges"] if (lambda a, b: a in have and b in have and a + b in have)(*m.split(" ", 1))]

    kv = []

    def s(x):
        b = x.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    def put(k, t, v):
        kv.append(s(k) + struct.pack("<I", t) + v)

    def strs(k, xs):
        put(k, 9, struct.pack("<IQ", 8, len(xs)) + b"".join(s(x) for x in xs))

    put("general.architecture", 8, s(meta["general.architecture"]))
    put("tokenizer.ggml.model", 8, s(meta["tokenizer.ggml.model"]))
    put("tokenizer.ggml.pre", 8, s(meta["tokenizer.ggml.pre"]))
    strs("tokenizer.ggml.tokens", kept)
    put("tokenizer.ggml.token_type", 9, struct.pack("<IQ", 5, len(kept)) + b"".join(struct.pack("<i", types[i]) for i in keep))
    strs("tokenizer.ggml.merges", merges)
    for k in ["bos_token_id", "eos_token_id", "unknown_token_id", "padding_token_id"]:
        assert meta["tokenizer.ggml." + k] < 1000
        put("tokenizer.ggml." + k, 4, struct.pack("<I", meta["tokenizer.ggml." + k]))
    for k in ["add_bos_token", "add_eos_token"]:
        put("tokenizer.ggml." + k, 7, struct.pack("<?", meta["tokenizer.ggml." + k]))
    out = b"GGUF" + struct.pack("<IQQ", 3, 0, len(kv)) + b"".join(kv)
    out += b"\0" * (-len(out) % 32)
    sys.stdout.buffer.write(out)
    print(f"{len(kept)} tokens ({len(kept) - fixed} beyond the control and byte tokens), {len(merges)} merges, "
          f"{len(out)} bytes", file=sys.stderr)


main()
