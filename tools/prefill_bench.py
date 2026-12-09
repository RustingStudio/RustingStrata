#!/usr/bin/env python3
# pip install tiktoken
#
# Prefill throughput + needle-recall benchmark for the paged KV cache (`--kv-stream`).
#
# For each context length, builds a ~L-token haystack of varied clutter (token-sampled from a large
# corpus) with a planted random key at mid-depth + the find-the-key question, runs `rustingstrata
# generate --kv-stream`, + reports: the prefill tok/s, the STRATA_KV_PROF stream-vs-layers breakdown
# (summed over the prefill chunks), + whether the key was recalled. This shows where the long-context
# prefill time goes ‒ the paged KV streaming coordination (prepare + write-back + load + the ring
# stream-ins) vs the attention + FFN layer compute ‒ to guide the resident-budget / pipelining work.
#
# Usage (from the repo root or tools/; the binary is found via --bin, defaulting to target/release):
#   python3 tools/prefill_bench.py                     # 16K / 64K / 128K, one rep each
#   python3 tools/prefill_bench.py --reps 2            # two haystacks per length
#   python3 tools/prefill_bench.py --lengths 16384,65536   # a subset
#   python3 tools/prefill_bench.py --gen-only          # write the haystacks + keys, don't run
import argparse
import random
import subprocess  # nosec B404
import sys
import os
import pathlib
import re
import tempfile
import tiktoken

ap = argparse.ArgumentParser()
ap.add_argument("--filler", default=os.environ.get("STRATA_FILLER"),
                help="a large varied text; its tokens are the clutter pool (a book, docs, a changelog). "
                     "Default $STRATA_FILLER, else a built-in sample corpus.")
ap.add_argument("--model", default=os.environ.get("STRATA_MODEL"),
                help="the model GGUF to bench. Default $STRATA_MODEL (required if unset).")
ap.add_argument("--ple", default=None, help="pass --ple through to the binary (per-layer n-gram table GGUF)")
ap.add_argument("--mtp", type=int, default=None, help="pass --mtp N through to the binary (0 = omit / use calibration)")
ap.add_argument("--bin", default="./rustingstrata", help="the rustingstrata binary (a missing ./rustingstrata falls back to target/release, then target/debug)")
ap.add_argument("--lengths", default="16384,65536,131072", help="comma-separated haystack token lengths")
ap.add_argument("--encoding", default="cl100k_base")
ap.add_argument("--reps", type=int, default=1, help="fresh haystacks per length (new seed + key + clutter each)")
ap.add_argument("--depth", type=float, default=0.5, help="needle depth (fraction of the context)")
ap.add_argument("--n", type=int, default=1024, help="tokens to generate after the prompt")
ap.add_argument("--kv", default="q8")
ap.add_argument("--kv-resident-mib", type=int, default=None, help="the paged pool's resident budget (MiB; unset: the binary's STRATA_KV_RESIDENT_MIB or its default)")
ap.add_argument("--kv-resident-mib-decode", type=int, default=None, help="the decode resident budget (MiB; the pool grows to max(prefill, decode), prefill keeps the smaller active cap; unset: no separate decode budget)")
ap.add_argument("--no-kv", action="store_true", help="run the contiguous baseline (omit --kv-stream): the A/B for the paged path")
ap.add_argument("--vram-margin", type=int, default=0, help="--vram-margin for the run (0 = omit)")
ap.add_argument("--backend", default=None, help="pass --backend through to the binary (e.g. hip or vulkan); unset: the binary picks its default")
ap.add_argument("--timeout", type=int, default=3600, help="seconds per run before it's killed (0 = no timeout)")
ap.add_argument("--out", default=os.path.join(tempfile.gettempdir(), "prefill_bench"),
                help="where to write the haystacks")
ap.add_argument("--seed", type=int, default=None, help="base RNG seed (default: random each run)")
ap.add_argument("--gen-only", action="store_true", help="write the haystacks + keys, don't run")
a = ap.parse_args()

# The binary: --bin as given, else the repo's release build, then its debug build.
if not os.path.exists(a.bin):
    root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
    for cand in (os.path.join(root, "target", "release", "rustingstrata"), os.path.join(root, "target", "debug", "rustingstrata")):
        if os.path.exists(cand):
            a.bin = cand
            break
    else:
        sys.exit(f"no rustingstrata binary at {a.bin}")

enc = tiktoken.get_encoding(a.encoding)
# --filler and --model have no defaults baked in (they are machine-specific): take $STRATA_FILLER /
# $STRATA_MODEL, or pass them. Both are required.
if not a.filler or not os.path.isfile(a.filler):
    sys.exit(f"no --filler (or $STRATA_FILLER): {a.filler!r} is not a readable file — pass a large varied text whose tokens become the clutter pool")
if not a.model or not os.path.isfile(a.model):
    sys.exit(f"no --model (or $STRATA_MODEL): {a.model!r} is not a readable GGUF")
with open(a.filler, "r", encoding="utf-8") as f:
    filler = f.read()
# The clutter is coherent contiguous slices of the filler, never token soup: random BPE tokens decode
# to broken syntax that drops Qwen4 into repetition loops even on the contiguous engine. Units are
# paragraphs, with oversized ones split at line boundaries (<= UNIT tokens each) so the length target
# is met within one unit.
UNIT = 256
units = []   # (text, paragraph start)
for p in (q.strip() for q in filler.split("\n\n")):
    if not p:
        continue
    if len(enc.encode(p)) <= UNIT:
        units.append((p, True))
        continue
    cur, n, first = [], 0, True
    for line in p.split("\n"):
        lt = len(enc.encode(line)) + 1
        if n + lt > UNIT and cur:
            units.append(("\n".join(cur), first))
            first, cur, n = False, [], 0
        cur.append(line)
        n += lt
    if cur:
        units.append(("\n".join(cur), first))
utok = [len(enc.encode(u[0])) for u in units]
if sum(utok) < 4096:
    sys.exit(f"the --filler is only {sum(utok)} tokens; point it at a larger text")

def make_key(rng):
    letters = "".join(rng.choice("ABCDEFGHJKLMNPRstuvwxz") for _ in range(6))
    return f"{letters}-{rng.randrange(1000, 10000)}"

def gen_haystack(rng, length):
    key = make_key(rng)
    needle = f"The archive access code is {key}."
    nt_len = len(enc.encode(needle))
    if nt_len >= length:
        sys.exit("the needle is longer than the haystack")
    remaining = length - nt_len
    j = max(1, remaining // 100)
    before = max(0, min(remaining, int(a.depth * remaining) + rng.randrange(-j, j + 1)))
    after = remaining - before
    # Contiguous unit slices from a random start, wrapping at unit boundaries when the filler runs
    # out; the needle goes in as its own paragraph between them.
    at = [rng.randrange(len(units))]
    def take(target):
        parts, n = [], 0
        while n < target:
            i = at[0] % len(units)
            at[0] += 1
            parts.append(units[i])
            n += utok[i]
        text = ""
        for k, (u, first) in enumerate(parts):
            text += u if k == 0 else ("\n\n" if first else "\n") + u
        return text, n
    before_text, nb = take(before)
    after_text, _ = take(after)
    text = before_text + "\n\n" + needle + "\n\n" + after_text + "\n\nQuestion: What is the archive access code?\n"
    return text, key

def run_one(hp, key, ctx):
    env = dict(os.environ)
    env["STRATA_KV_PROF"] = "1"   # the per-chunk stream-vs-layers breakdown in prefill_chunk_seq
    cmd = [a.bin, "generate", "--model", a.model, "--prompt", "-", "--ctx", str(ctx),
           "--kv", a.kv, "--gpu", "-n", str(a.n)]
    if not a.no_kv:
        cmd.append("--kv-stream")
        if a.kv_resident_mib is not None:
            cmd += ["--kv-resident-mib", str(a.kv_resident_mib)]
        if a.kv_resident_mib_decode is not None:
            cmd += ["--kv-resident-mib-decode", str(a.kv_resident_mib_decode)]
    if a.vram_margin > 0:
        cmd += ["--vram-margin", str(a.vram_margin)]
    if a.backend:
        cmd += ["--backend", a.backend]
    if a.ple:
        cmd += ["--ple", a.ple]
    if a.mtp is not None:
        cmd += ["--mtp", str(a.mtp)]
    with open(hp, "r", encoding="utf-8") as stdin:
        proc = subprocess.run(cmd, stdin=stdin, capture_output=True, text=True, env=env,  # nosec B603
                              timeout=(a.timeout if a.timeout > 0 else None))
    out = (proc.stdout or "") + "\n" + (proc.stderr or "")
    return key in out, out

def parse(out):
    out = re.sub("\x1b\\[[0-9;]*[A-Za-z]", "", out)   # strip ANSI styling so the patterns match the plain text
    # The overall prefill rate: the final "prompt N tok X tok/s" line, else the last "prefill: X tok/s".
    prompts = re.findall(r"prompt (\d+) tok ([\d.]+) tok/s", out)
    rate = float(prompts[-1][1]) if prompts else None
    n_tok = int(prompts[-1][0]) if prompts else None
    # The decode rate from the same line's "gen N tok X tok/s" half.
    gens = re.findall(r"gen (\d+) tok ([\d.]+) tok/s", out)
    gen_rate = float(gens[-1][1]) if gens else None
    if rate is None:
        pf = re.findall(r"prefill: ([\d.]+) tok/s", out)
        rate = float(pf[-1]) if pf else None
    # The STRATA_KV_PROF breakdown, summed over the prefill chunks.
    prof = re.findall(r"KVPROF chunk at \d+ \+\d+ tok: stream ([\d.]+) ms, layers ([\d.]+) ms", out)
    stream_ms = sum(float(s) for s, _ in prof) if prof else None
    layers_ms = sum(float(l) for _, l in prof) if prof else None
    return rate, n_tok, stream_ms, layers_ms, len(prof), gen_rate

def main():
    rng = random.Random(a.seed) if a.seed is not None else random.Random()  # nosec B311: filler-text sampling, not crypto
    pathlib.Path(a.out).mkdir(parents=True, exist_ok=True)
    lengths = [int(x) for x in a.lengths.split(",")]
    rows = []
    for length in lengths:
        ctx = length + a.n + 4096
        for rep in range(a.reps):
            text, key = gen_haystack(rng, length)
            hp = os.path.join(a.out, f"hay_L{length}_r{rep + 1}.txt")
            with open(hp, "w", encoding="utf-8") as f:
                f.write(text)
            if a.gen_only:
                print(f"[gen-only] L={length} rep {rep + 1}: key {key} -> {hp}")
                continue
            print(f"[run] L={length} rep {rep + 1}: key {key} ({hp}) ...", flush=True)
            reason = ""
            try:
                recalled, out = run_one(hp, key, ctx)
                # The model's BPE counts the prompt higher than this script's tiktoken estimate (a couple of
                # percent at 256K), so the ctx refusal names the real count: rerun with it + generation + margin.
                m = re.search(r"the prompt is (\d+) tokens, more than --ctx", out)
                if m:
                    ctx = int(m.group(1)) + a.n + 1024
                    recalled, out = run_one(hp, key, ctx)
                reason=f"({out})"
            except subprocess.TimeoutExpired:
                recalled, out = False, "(timed out)"
                reason="(timed out)"
            except Exception as e:
                recalled, out = False, f"(error: {e})"
                reason=f"(error: {e})"
            rate, n_tok, stream_ms, layers_ms, nchunks, gen_rate = parse(out)
            rows.append((length, rep + 1, key, recalled, rate, n_tok, stream_ms, layers_ms, nchunks, gen_rate))
            line = f"   -> recall {'YES' if recalled else f"NO -> {reason}"}"
            # The VRAM accounting of the run (what the pool took from the expert cache / prefill scratch), so an
            # A/B is interpretable without re-running: the memory line, the resident-expert count, and any
            # auto-chunk halving the load triggered.
            mem = re.search(r"GPU memory: .*?KV (\d+) MB.*?(\d+) of (\d+) experts on the GPU in (\d+) MB", out)
            if mem:
                line += f" | kv {mem.group(1)} MB, experts {mem.group(2)}/{mem.group(3)} ({mem.group(4)} MB)"
            half = re.search(r"prefill chunk (\d+) leaves too little VRAM, loading again with (\d+)", out)
            if half:
                line += f" | CHUNK HALVED {half.group(1)}->{half.group(2)}"
            if rate:
                line += f" | prefill {rate:.1f} tok/s" + (f" ({n_tok} tok)" if n_tok else "")
            if gen_rate:
                line += f" | decode {gen_rate:.1f} tok/s"
            if stream_ms:
                line += f" | stream {stream_ms:.0f} ms / layers {layers_ms:.0f} ms over {nchunks} chunks"
            print(line, flush=True)
            if not recalled:
                tail = [l for l in out.strip().split("\n") if l.strip()]
                print("   output tail: " + " | ".join(l[:120] for l in tail[-3:]), flush=True)
    if rows:
        print("\n=== summary ===")
        for (length, rep, key, recalled, rate, n_tok, stream_ms, layers_ms, nchunks, gen_rate) in rows:
            rate_s = f"{rate:.1f}" if rate else "-"
            stream_s = f"{stream_ms:.0f}" if stream_ms else "-"
            layers_s = f"{layers_ms:.0f}" if layers_ms else "-"
            gen_s = f"{gen_rate:.1f}" if gen_rate else "-"
            print(f"L={length:>7} rep{rep}  recall {'YES' if recalled else 'NO':>3}  "
                  f"prefill {rate_s:>8} tok/s  decode {gen_s:>6} tok/s  stream {stream_s:>7} ms  layers {layers_s:>7} ms")
        print("--- per-length means ---")
        for length in lengths:
            rs = [r for r in rows if r[0] == length]
            rates = [r[4] for r in rs if r[4]]
            streams = [r[6] for r in rs if r[6]]
            layers = [r[7] for r in rs if r[7]]
            gens = [r[9] for r in rs if r[9]]
            recalls = sum(1 for r in rs if r[3])
            mean = f"{sum(rates) / len(rates):.1f}" if rates else "-"
            sm = f"{sum(streams) / len(streams):.0f}" if streams else "-"
            lm = f"{sum(layers) / len(layers):.0f}" if layers else "-"
            gm = f"{sum(gens) / len(gens):.1f}" if gens else "-"
            print(f"L={length:>7}: mean prefill {mean:>8} tok/s | mean decode {gm:>6} tok/s | mean stream {sm:>7} ms | mean layers {lm:>7} ms | {recalls}/{len(rs)} recalled")

main()
