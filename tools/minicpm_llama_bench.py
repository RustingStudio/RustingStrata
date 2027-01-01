"""Replay a RustingStrata text benchmark on an isolated local llama-server.

Run after stopping RustingStrata. See docs/results/minicpm-bench.md. The server
receives prompt token IDs and must have the same GGUF loaded.
"""
import json
import struct
import sys
import urllib.request


def fingerprint(tokens):
    h = 0xcbf29ce484222325
    for byte in struct.pack(f"<{len(tokens)}I", *tokens):
        h = ((h ^ byte) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return f"{h:016x}"


def score(rows, runs, ids, binary, model):
    """Check one copy of each divergent continuation on identical histories."""
    import subprocess

    if len(rows) != len(runs):
        raise SystemExit("incomplete llama.cpp benchmark")
    seen = set()
    for rs, row in zip(runs, rows):
        n = rs["pp"]
        prompt = ids[:n]
        if (row["pp"] != n or row["prompt_fnv1a64"] != rs["prompt_fnv1a64"] or
                fingerprint(prompt) != rs["prompt_fnv1a64"] or
                len(row["tokens"]) != rs["generated"] or
                fingerprint(row["tokens"]) != row["output_fnv1a64"]):
            raise SystemExit(f"mismatched benchmark data at {n}")
        key = (n, row["output_fnv1a64"])
        if key in seen or key[1] == rs["output_fnv1a64"]:
            continue
        seen.add(key)
        cmd = [binary, "score", "--model", model, "--backend", "cuda", "--gpu",
               "--threads", "6", "--ctx", "66048", "--chunk", "2048",
               "--fixed-experts", "--kv", "f16", "--mtp", "0", "--input", "-"]
        request = dict(prompt=prompt, continuation=row["tokens"])
        result = json.loads(subprocess.check_output(cmd, input=json.dumps(request), text=True))
        if len(result["argmax"]) != len(row["tokens"]):
            raise SystemExit(f"incomplete score at {n}")
        mismatches = []
        for i, (ref, actual) in enumerate(zip(row["tokens"], result["argmax"])):
            if actual != ref:
                mismatches.append(dict(position=i + 1, llama=ref, rustingstrata=actual,
                                       top5=result["top5"][i]))
        print(json.dumps(dict(pp=n, positions=len(row["tokens"]), mismatches=mismatches)), flush=True)


def main():
    if len(sys.argv) not in (3, 6):
        raise SystemExit("usage: minicpm_llama_bench.py bench.json tokens.json [llama.jsonl rustingstrata model.gguf]")
    with open(sys.argv[1]) as f:
        runs = json.load(f)["runs"]
    with open(sys.argv[2]) as f:
        ids = json.load(f)["tokens"]
    if len(sys.argv) == 6:
        with open(sys.argv[3]) as f:
            return score([json.loads(line) for line in f], runs, ids, *sys.argv[4:])
    for i, rs in enumerate([runs[0]] + runs):
        n = rs["pp"]
        prompt = ids[:n]
        if len(prompt) != n or fingerprint(prompt) != rs["prompt_fnv1a64"]:
            raise SystemExit(f"prompt mismatch at {n}")
        steps = rs["generated"]
        # The first sampled token comes from prefill. Request one more so
        # llama.cpp feeds the same number of tokens as the greedy bench.
        req = dict(prompt=prompt, n_predict=steps + 1, temperature=0,
                   repeat_penalty=1.0, ignore_eos=True, return_tokens=True,
                   cache_prompt=False)
        with urllib.request.urlopen("http://127.0.0.1:18655/completion",
                                    json.dumps(req).encode(), timeout=600) as response:
            result = json.load(response)
        t = result["timings"]
        if (t["cache_n"] != 0 or t["prompt_n"] != n or
                t["predicted_n"] != steps + 1 or len(result["tokens"]) != steps + 1):
            raise SystemExit(f"unexpected token counts at {n}: {t}")
        if i == 0:
            continue
        tokens = result["tokens"][:steps]
        row = dict(pp=n, prompt_fnv1a64=fingerprint(prompt),
                   output_fnv1a64=fingerprint(tokens), prefill_tok_s=t["prompt_per_second"],
                   decode_tok_s=steps * 1000 / t["predicted_ms"], timings=t, tokens=tokens)
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
