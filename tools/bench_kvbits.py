"""Paired batch-one CUDA KV benchmarks. Requires nvidia-ml-py."""
import argparse
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import time

import pynvml as nv


def trial(args, mode, length, ids_path):
    cmd = [args.binary, args.model, "--length", str(length), "--decode", str(args.decode)]
    compressed = mode == "kvbits" or mode.startswith("keep")
    if compressed:
        cmd.extend(["--codec", args.codec])
    if mode.startswith("keep"):
        cmd.extend(["--keep-percent", mode[4:]])
    if args.prompt_file:
        cmd.extend(["--prompt-file", args.prompt_file])
    if args.layerwise:
        cmd.append("--layerwise")
    if ids_path:
        cmd.extend(["--ids", ids_path])
    env = {k: v for k, v in os.environ.items() if not k.startswith("STRATA_")}
    env["STRATA_KV"] = "f16" if compressed else mode
    env["STRATA_FIXED_EXPERTS"] = "1"
    if args.no_graph:
        env["STRATA_NO_GRAPH"] = "1"
    samples = []
    others = set()
    with tempfile.TemporaryFile() as logs, subprocess.Popen(
            cmd, env=env, stdout=logs, stderr=subprocess.STDOUT) as proc:
        while proc.poll() is None:
            for process in nv.nvmlDeviceGetComputeRunningProcesses(device):
                if process.pid == proc.pid:
                    samples.append((time.monotonic(), process.usedGpuMemory))
                else:
                    others.add(process.pid)
            time.sleep(.01)
        logs.seek(0)
        log = logs.read().decode()
        if proc.returncode:
            raise RuntimeError(log)
        row = json.loads(next(s for s in reversed(log.splitlines()) if s.startswith('{"')))
    if not samples:
        raise RuntimeError("No process VRAM samples. Check NVML device selection.")
    # Work backwards from the last sample with the model resident and
    # keep the middle of the timed decode interval, clear of teardown.
    resident = [t for t, b in samples if b > 2 * 2**30]
    if not resident:
        raise RuntimeError("Could not sample a resident model on NVML device zero.")
    last = max(resident)
    used = [b for t, b in samples if .25 * row["decode_s"] < last - t < .75 * row["decode_s"]]
    if not used:
        raise RuntimeError("No decode VRAM samples. Try a longer --decode run.")
    row.update(mode=mode, graphs_enabled=not args.no_graph, other_compute_pids=sorted(others),
               peak_mib=max(b for t, b in samples) / 2**20,
               decode_mib=statistics.median(used) / 2**20)
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("codec")
    parser.add_argument("--binary", default="target/release/examples/kvbits_cuda")
    parser.add_argument("--decode", type=int, default=32)
    parser.add_argument("--no-graph", action="store_true", help="disable CUDA graphs in every mode")
    parser.add_argument("--lengths", nargs="+", type=int, default=[64, 128, 132, 148, 2048, 4096, 8192, 8192])
    parser.add_argument("--modes", nargs="+", choices=["kvbits", "keep50", "keep25", "q4", "q2"])
    parser.add_argument("--prompt-file", help="use prefixes of a UTF-8 file instead of the built-in prompt")
    parser.add_argument("--layerwise", action="store_true", help="use full-history KVBits as the reference")
    args = parser.parse_args()
    baseline = "kvbits" if args.layerwise else "f16"
    modes = args.modes or (["kvbits"] if args.layerwise else ["kvbits", "q4", "q2"])
    if args.layerwise and any(mode in ("q4", "q2") for mode in modes):
        parser.error("--layerwise supports kvbits, keep50 and keep25")
    modes = list(dict.fromkeys([baseline, *modes]))
    limit = 262144 if args.layerwise else 32768
    if args.decode < 1 or any(n < 32 or n + args.decode + 2 > limit for n in args.lengths):
        parser.error(f"need at least 32 prompt tokens, 1 decode step and 2 warmups within {limit} tokens")
    nv.nvmlInit()
    device = nv.nvmlDeviceGetHandleByIndex(0)
    print(f"Reference: {baseline} | prefill and decode in tokens/s | VRAM in MiB", file=sys.stderr)
    print(" tokens mode      prefill  decode    peak  decode VRAM    matches", file=sys.stderr)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "ids.json"
        for length in args.lengths:
            # One F16 layer plus the code accumulator, packed rows, rotations
            # and observation scratch, or 36 F16 layers for regular prefill.
            per_token = 24 * 1024 if args.layerwise else 147456
            if nv.nvmlDeviceGetMemoryInfo(device).free < (3500 << 20) + (length + args.decode + 16) * per_token:
                raise RuntimeError(f"Insufficient free VRAM for {length} tokens. Retry on an idle GPU.")
            for mode in modes:
                row = trial(args, mode, length, None if mode == baseline else path)
                if mode == baseline:
                    reference = row["top"]
                    path.write_text(json.dumps(reference[:-1]))
                row["reference"] = baseline
                row["matches"] = sum(x == y for x, y in zip(reference[3:], row["top"][3:]))
                shared = "  shared GPU" if row["other_compute_pids"] else ""
                print(f"{length:7} {mode:8} {row['pp']:8.1f} {row['tg']:7.1f} {row['peak_mib']:7.0f}"
                      f" {row['decode_mib']:12.0f} {row['matches']:6}/{args.decode}{shared}", file=sys.stderr)
                print(json.dumps(row), flush=True)
