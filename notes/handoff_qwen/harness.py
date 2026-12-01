"""Same prompts for both engines: strata-128k-test's build() text, streamed, timed on the client.
usage: harness.py PORT LABEL SIZES...   (first size is the warm-up)
Results go to $STRATA_HARNESS_OUT/<LABEL>.jsonl, or ./harness-out when that is unset."""
import json, os, sys, time, urllib.request
port, label, sizes = sys.argv[1], sys.argv[2], [int(s) for s in sys.argv[3:]]
url = f"http://127.0.0.1:{port}/v1/chat/completions"
if not url.startswith("http://127.0.0.1:"):
    sys.exit(f"harness.py: refusing {url}, only the loopback server is read")
if not label or label in (".", "..") or os.sep in label or (os.altsep and os.altsep in label):
    sys.exit(f"harness.py: label {label!r} is not a plain file name")
outdir = os.environ.get("STRATA_HARNESS_OUT") or "harness-out"
os.makedirs(outdir, exist_ok=True)
outpath = os.path.join(outdir, f"{label}.jsonl")
para = ("Strata runs a mixture-of-experts model on one graphics card plus system RAM, keeping the "
        "most-used experts in RAM and reading the rest from the model files. This paragraph exists "
        "only to make a prompt long enough to measure prefill speed on this machine. ")


def record(rec):
    """Print and append one result line. The file is opened per line, so a crash keeps what already ran."""
    line = json.dumps(rec)
    print(line, flush=True)
    with open(outpath, "a") as f:
        f.write(line + "\n")


for i, t in enumerate(sizes):
    need = int(t * 4.886)
    body = (para * (need // len(para) + 1))[:need]
    text = f"Section {t} of a long-context test.\n\n{body}\n\nIn one sentence, summarize the text above."
    req = {"model": "x", "messages": [{"role": "user", "content": text}], "max_tokens": 64,
           "reasoning_effort": "none", "chat_template_kwargs": {"enable_thinking": False},
           "temperature": 0, "stream": True, "stream_options": {"include_usage": True}}
    r = urllib.request.Request(url, json.dumps(req).encode(), {"Content-Type": "application/json"})
    t0 = time.time(); tf = tl = None; n = 0; usage = None; reply = ""
    with urllib.request.urlopen(r, timeout=3600) as resp:
        for line in resp:
            line = line.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]": continue
            d = json.loads(line[5:])
            if d.get("usage"): usage = d["usage"]
            for c in d.get("choices", []):
                dl = c.get("delta", {})
                s = (dl.get("content") or "") + (dl.get("reasoning_content") or "")
                if s:
                    now = time.time(); tf = tf or now; tl = now; n += 1; reply += s
    pt = usage["prompt_tokens"] if usage else None
    ct = usage["completion_tokens"] if usage else n
    if tf is None:
        record({"label": label, "target": t, "warmup": i == 0, "prompt_tokens": pt,
                "completion_tokens": ct, "chunks": 0, "error": "no content chunk", "reply": reply[:200]})
        continue
    assert tl is not None, "a content chunk set tf but not tl"
    record({"label": label, "target": t, "warmup": i == 0, "prompt_tokens": pt, "completion_tokens": ct,
            "chunks": n, "ttft_s": round(tf - t0, 3), "decode_s": round(tl - tf, 3),
            "prefill_tps": round(pt / (tf - t0), 1) if pt else None,
            "decode_tps": round((ct - 1) / (tl - tf), 2) if ct > 1 and tl > tf else None, "reply": reply[:200]})
