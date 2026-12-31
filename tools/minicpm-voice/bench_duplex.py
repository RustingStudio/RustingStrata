"""Replay a mono PCM16 question in real time. See docs/MINICPM_VOICE.md."""

import array
import subprocess
import sys
import threading
import time
import wave


def main():
    if len(sys.argv) < 5:
        raise SystemExit("usage: bench_duplex.py question.wav reply.wav rustingstrata voice [flags]")
    source, destination, *command = sys.argv[1:]
    with wave.open(source, "rb") as wav:
        if wav.getparams()[:3] != (1, 2, 16000):
            raise SystemExit("expected mono 16 kHz PCM16 input")
        data = wav.readframes(wav.getnframes())
    samples = array.array("h", data)
    if sys.byteorder != "little":
        samples.byteswap()
    end = max((i + 1 for i, v in enumerate(samples) if abs(v) > 800), default=0)
    if not end:
        raise SystemExit("input never exceeded the activity threshold")

    ready = threading.Event()
    pcm = bytearray()
    first = []
    with subprocess.Popen(command + ["--duplex"], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE) as proc:
        def diagnostics():
            for line in proc.stderr:
                sys.stderr.buffer.write(line)
                if b"voice: input unit " in line:
                    ready.set()
            ready.set()

        def audio():
            while chunk := proc.stdout.read1(48000):
                if not pcm:
                    first.append(time.monotonic())
                pcm.extend(chunk)

        workers = [threading.Thread(target=f) for f in (diagnostics, audio)]
        for worker in workers:
            worker.start()
        try:
            proc.stdin.write(bytes(32000))
            proc.stdin.flush()
            if not ready.wait(180):
                raise SystemExit("warmup timed out")
            start = time.monotonic()
            # Supply five seconds of quiet input after the final question packet.
            for sec in range((len(data) + 31999) // 32000 + 5):
                time.sleep(max(0, start + sec + 1 - time.monotonic()))
                proc.stdin.write(data[sec * 32000:(sec + 1) * 32000].ljust(32000, b"\0"))
                proc.stdin.flush()
            proc.stdin.close()
            if proc.wait(timeout=180):
                raise SystemExit("voice process failed")
        finally:
            if proc.poll() is None:
                proc.kill()
            for worker in workers:
                worker.join()
    if not pcm or len(pcm) % 2:
        raise SystemExit("missing or incomplete PCM16 reply")
    with wave.open(destination, "wb") as wav:
        wav.setparams((1, 2, 24000, 0, "NONE", ""))
        wav.writeframes(pcm)
    print(f"first PCM {first[0] - start - end / 16000:.3f} s after last active sample")
    print(f"output {len(pcm) / 48000:.3f} s")


if __name__ == "__main__":
    main()
