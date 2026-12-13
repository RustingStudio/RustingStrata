"""Run independent Qwen4 sessions on a Windows CUDA workstation (Python 3.9+)."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import socket
# Start the release executable and read Windows telemetry using argument lists.
import subprocess  # nosec B404
import sys
import threading
import time

from check_code import check
from workload import FIXTURES, check_reuse, check_tool, follow_up, local_response, make_request, stream

SEED = Path(__file__).with_name("profile-qwen4exp-40x256-912.f32")
SEED_SHA256 = "dd963dcdb0caa99cc305a782a82b619a267c9fc1bd0e9295d9f40b10b913b57f"

# Report process-scoped WDDM counters, not total system GPU allocation.
COUNTERS = """
$p = Get-CimInstance Win32_PerfFormattedData_GPUPerformanceCounters_GPUProcessMemory |
    Where-Object { $_.Name -like 'pid_PIDVALUE_*' }
$r = Get-Process -Id PIDVALUE -ErrorAction Stop
[pscustomobject]@{
  dedicated_bytes = ($p | Measure-Object DedicatedUsage -Sum).Sum
  shared_bytes = ($p | Measure-Object SharedUsage -Sum).Sum
  working_set_bytes = $r.WorkingSet64
  free_host_kib = (Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory
} | ConvertTo-Json -Compress
"""


def monitor(pid, samples, stop, pwsh, nvidia_smi):
    # This script is fixed; the only substitution is the numeric PID from Popen.
    script = COUNTERS.replace("PIDVALUE", str(pid))
    first_sample = None
    while not stop.is_set():
        sample = {}
        try:
            # Absolute pwsh.exe; the script contains only the static counters and an OS-issued PID.
            result = subprocess.run([pwsh, "-NoProfile", "-Command", script],  # nosec B603
                                    check=True, capture_output=True, text=True, timeout=15)
            sample = json.loads(result.stdout)
            now = time.monotonic()
            if first_sample is None:
                first_sample = now
            sample["seconds_from_first_sample"] = round(now - first_sample, 3)
            # Absolute nvidia-smi.exe and fixed telemetry fields.
            gpu = subprocess.run([nvidia_smi, "--query-gpu=memory.used,memory.free,clocks.current.sm,"  # nosec B603
                                  "clocks.current.memory,power.draw", "--format=csv,noheader"],
                                 check=True, capture_output=True, text=True, timeout=15)
            sample["nvidia_smi"] = gpu.stdout.strip()
        except (OSError, subprocess.SubprocessError, ValueError) as err:
            sample["error"] = str(err)
        samples.append(sample)
        stop.wait(10)


def fingerprint(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return {"name": path.name, "bytes": path.stat().st_size, "sha256": digest.hexdigest()}


def wait_ready(proc, log, port, depth, chunk):
    deadline = time.monotonic() + 600
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"Server exited during startup; see {log}")
        text = log.read_text(encoding="utf8", errors="replace")
        if "loaded qwen4-35b-a3b" in text:
            settings = rf"settings: ctx {depth * 1024}, kv q8, chunk {chunk} .*mtp 1 \("
            if "cuda device " not in text or not re.search(settings, text):
                raise RuntimeError(f"Unexpected backend or effective flags; see {log}")
            with local_response(port, "/v1/models") as response:
                model = json.load(response)["data"][0]
            if model["id"] != "qwen4-35b-a3b" or model["meta"]["n_ctx"] != depth * 1024:
                raise RuntimeError(f"Unexpected model metadata: {model}")
            return model
        time.sleep(1)
    raise TimeoutError(f"Server startup timed out; see {log}")


def trial(args, depth, rep, env, cache_dir):
    tag = f"{depth}k-r{rep}"
    log_path = args.out / f"{tag}.log"
    receipt = {"depth_k": depth, "rep": rep, "seed_sha256": SEED_SHA256, "memory_samples": []}
    shutil.copyfile(SEED, cache_dir / SEED.name)
    # Only use the process started by this run. An occupied port fails the preflight.
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", args.port))
    addr = f"127.0.0.1:{args.port}"
    chunk = args.chunk or (2048 if depth == 512 else 4096)
    receipt["chunk"] = chunk
    command = [
        str(args.exe), "serve", "--model", str(args.model), "--alias", "qwen4-35b-a3b", "--addr", addr,
        "--gpu", "--backend", "cuda", "--ctx", str(depth * 1024), "--kv", "q8", "--chunk", str(chunk),
        "--vram-margin", "512", "--parallel", "1", "--threads", "6", "--mtp", "1", "--arena", "--prefill-cpu",
        # Greedy, so a rerun gives the same replies (a bare serve samples with the GGUF's general.sampling defaults).
        "--temp", "0",
    ]
    receipt["command"] = command
    with log_path.open("w", encoding="utf8") as log:
        # The operator selects the local .exe. Model and settings are arguments; generated text never enters argv.
        proc = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT)  # nosec B603
        stop = threading.Event()
        watcher = threading.Thread(target=monitor, args=(proc.pid, receipt["memory_samples"], stop,
                                                         args.pwsh, args.nvidia_smi), daemon=True)
        try:
            receipt["model"] = wait_ready(proc, log_path, args.port, depth, chunk)
            watcher.start()
            body, targets = make_request(depth)
            text = body["messages"][1]["content"]
            receipt["user_text_sha256"] = hashlib.sha256(text.encode()).hexdigest()
            first = receipt["tool_turn"] = stream(args.port, body)
            receipt["tool_passed"] = False
            check_tool(first, depth, targets)
            receipt["tool_passed"] = True
            second = receipt["code_turn"] = stream(args.port, follow_up(body, first["tool_calls"]))
            check_reuse(first, second)
            check(second)
            receipt["passed"] = True
        except Exception as exc:
            receipt.update(passed=False, error=str(exc))
        finally:
            stop.set()
            if watcher.is_alive():
                watcher.join()
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
    log_text = log_path.read_text(encoding="utf8", errors="replace")
    receipt["plan"] = next((line.split("plan: ", 1)[1] for line in log_text.splitlines()
                            if "plan: weights+" in line), None)
    if not receipt["passed"]:
        receipt["server_errors"] = [line for line in log_text.splitlines() if "error:" in line]
    receipt["mtp_accepted_drafted"] = [
        [int(a), int(n)] for a, n in re.findall(r"MTP drafts accepted (\d+)/(\d+)", log_text)
    ]
    (args.out / f"{tag}.json").write_text(json.dumps(receipt, indent=2), encoding="utf8")
    print(f"{tag}: {receipt.get('error', 'pass')}", flush=True)
    return receipt["passed"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, required=True, help="RustingStrata executable")
    parser.add_argument("--model", type=Path, required=True, help="UD-Q4_K_M shard 1")
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    parser.add_argument("--sizes", nargs="+", choices=FIXTURES, type=int, default=list(FIXTURES))
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--port", type=int, default=18989)
    parser.add_argument("--chunk", type=int, help="Override the reported chunk size for all selected windows")
    args = parser.parse_args()
    if os.name != "nt":
        parser.error("The controlled runner uses the Windows release, profile directory and WDDM memory counters")
    pwsh, nvidia_smi = shutil.which("pwsh.exe"), shutil.which("nvidia-smi.exe")
    if not pwsh or not nvidia_smi:
        parser.error("Memory sampling requires PowerShell 7 (pwsh) and nvidia-smi on PATH")
    args.pwsh = str(Path(pwsh).resolve(strict=True))
    args.nvidia_smi = str(Path(nvidia_smi).resolve(strict=True))
    if args.reps < 1 or len(set(args.sizes)) != len(args.sizes) or (args.chunk is not None and args.chunk < 1):
        parser.error("Use distinct sizes and positive repetition and chunk counts")
    args.exe, args.model = args.exe.resolve(strict=True), args.model.resolve(strict=True)
    if not args.exe.is_file() or args.exe.suffix.lower() != ".exe":
        parser.error("Pass the Windows RustingStrata executable")
    if "00001-of-00002" not in args.model.name:
        parser.error("Pass the first of the two published GGUF shards")
    second_shard = args.model.with_name(args.model.name.replace("00001-of-00002", "00002-of-00002")).resolve(strict=True)
    if hashlib.sha256(SEED.read_bytes()).hexdigest() != SEED_SHA256:
        parser.error("The expert routing seed does not match the measured seed")
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=False)
    cache_dir = args.out / "localappdata" / "rusting_strata"
    cache_dir.mkdir(parents=True)
    env = os.environ.copy()
    # Keep CUDA discovery, but avoid unrecorded inference overrides from the calling shell.
    for key in list(env):
        if key.startswith("STRATA_") and key != "STRATA_NVRTC":
            del env[key]
    env["LOCALAPPDATA"] = str(cache_dir.parent)
    ok = True
    for rep in range(1, args.reps + 1):
        for depth in args.sizes:
            passed = trial(args, depth, rep, env, cache_dir)
            ok = ok and passed
    # Hash after timing so walking both shards does not pre-warm the file cache.
    manifest = {
        "platform": platform.platform(), "python": platform.python_version(),
        "executable": fingerprint(args.exe), "ggufs": [fingerprint(args.model), fingerprint(second_shard)],
        "seed": fingerprint(SEED), "sizes": args.sizes, "reps": args.reps,
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
