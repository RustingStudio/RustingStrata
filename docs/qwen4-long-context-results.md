# Qwen4-35B-A3B at 128K and 256K on a 12 GB RTX 4070 Ti

A single agent read a deployment registry, called a tool with three checksums, then wrote a Python function after the tool replied. With 260,679 input tokens the first streamed tool call took 229–239 s to start. On the next turn the server reused 260,674 tokens and started returning code in 1.64–1.72 s.

## Measurements

Each row is one two-turn session. The first request had zero cached prompt tokens. TTFT is client wall time from the request to the first nonempty tool name, argument or text delta. Prefill and decode rates come from the server's response timings. Model loading and CUDA warm-up finished before timing.

| Window / run | Cold input | Cold TTFT (s) | Prefill (tok/s) | Tool decode (tok/s) | Warm code TTFT (s) | Code decode (tok/s) | Code turn total (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 131,072 / controlled | 130,305 | 88.83 | 1471.74 | 64.55 | 1.33 | 70.85 | 3.08 |
| 262,144 / controlled | 260,679 | 238.58 | 1094.55 | 58.57 | 1.72 | 59.08 | 3.61 |
| 262,144 / deployed server | 260,679 | 228.75 | 1141.83 | 60.71 | 1.64 | 56.13 | 3.86 |

| Run | Second input / cached tokens | Output tokens, tool / code | Accepted MTP drafts, tool | Accepted MTP drafts, code |
|---|---:|---:|---:|---:|
| 128K controlled | 130,545 / 130,300 | 117 / 126 | 46/59 (78.0%) | 58/65 (89.2%) |
| 256K controlled | 260,920 / 260,674 | 118 / 113 | 53/62 (85.5%) | 54/59 (91.5%) |
| 256K deployed | 260,920 / 260,674 | 118 / 126 | 55/64 (85.9%) | 57/64 (89.1%) |

At 256K the cached prefix covered 99.998% of the **original** input, or 99.906% of the second input. Both controlled runs started from the same saved adaptive expert profile. The deployed server used its existing profile. Each ran on a fresh server process. These are individual observations. This experiment did not benchmark llama.cpp.

## Hardware, model and placement

- Windows 11, NVIDIA driver 616.56, GeForce RTX 4070 Ti 12 GB (SM 8.9), Intel Core i5-14600KF, 64 GiB system RAM, one GPU, one client. CUDA kernels compiled with NVRTC 13.1.
- Official Windows release executable, SHA-256 `f39d72fe6a6171e05ba1661c9d8c19ff22e7cb650f6b3634abe4093a26f5e538`. [RustingStrata v1.5.1 source](https://github.com/RustingStudio/RustingStrata/tree/90fe6c89c2b42ef4a0c8840063ae1deae265ef9b)
- Qwen4-35B-A3B UD-Q4_K_M, two GGUF shards of 23,664,328,800 and 11,520,258,240 bytes (35.18 GB total). The server reports a training context of 1,048,576. Both runs used the model's RoPE settings. [GGUF files](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/85a51187d937d87d799be9a10fa30732ee31432c/UD-Q4_K_M)

| Controlled run | Q8 KV allocation | Resident experts / 10,496 | Peak dedicated GPU memory | Peak shared GPU memory | Peak process working set |
|---|---:|---:|---:|---:|---:|
| 128K | 1360 MiB | 2,665 | 10.59 GiB | 0.18 GiB | 14.65 GiB |
| 256K | 2720 MiB | 1,773 | 10.61 GiB | 0.18 GiB | 16.50 GiB |

Memory peaks are the largest observed Windows per-process samples, taken roughly every 10 s. The working set includes resident mapped file pages. At the end of the controlled 256K run, `nvidia-smi` reported 192 MiB free on the card. Other GPU users can change placement and latency.

## Reproduce

Start the server with both shards in the same directory. Use `--ctx 131072` for the 128K run. Restart the server between measurements to clear the prompt cache. Retain the server log for draft acceptance and the placement plan.

```sh
rustingstrata serve --model Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf --alias qwen4-35b-a3b --addr 127.0.0.1:8080 --gpu --backend cuda --ctx 262144 --kv q8 --chunk 4096 --vram-margin 512 --parallel 1 --threads 6 --mtp 1 --arena --prefill-cpu
```

The client below generates the measured prompts from deterministic checksums. Save it as `qwen4_long_context.py` and run `python qwen4_long_context.py 256` (or `128`). It uses the Python standard library. The requests use greedy sampling, thinking disabled, automatic tool choice, and output limits of 384 and 480 tokens. The server logged top-k 0, top-p 1, min-p 0, presence and frequency penalties 0, repeat penalty 1.

The client checks the three returned records in order and prints the generated code for inspection. For the functional check, the measured code was evaluated with a restricted AST interpreter. Given records `mod_a=ab12`, `mod_b=cd34`, then `mod_a=ef56`, all three functions returned `["cd34", "ef56", "cd34"]` for keys `["mod_b", "mod_a", "mod_b"]` and raised `KeyError` for a missing key. This tests retrieval and one small coding task at depth.

<details>
<summary>Python client</summary>

```python
import argparse
import hashlib
import json
import time
from urllib.request import Request, urlopen


def fixture(depth):
    prefix, salt, count = ("mod", "strata-fixture-", 5163) if depth == 128 else ("unit", "new256:", 10340)
    records = [
        {"key": f"{prefix}_{i:05d}", "checksum": hashlib.sha256(f"{salt}{i}".encode()).hexdigest()[:14]}
        for i in range(count)
    ]
    targets = [records[i] for i in (17, count // 2, count - 23)]
    keys = ", ".join(item["key"] for item in targets)
    text = "You are reviewing a Python deployment registry. Each line is a record containing an identifier and its immutable checksum.\n\n"
    text += "".join("# {key} checksum={checksum} enabled=true\n".format(**r) for r in records)
    text += (f"\nTask: locate the checksums for {keys}. Call report_checksums with records in that order, "
             "using each exact key and checksum. Return the requested tool call only.")
    return text + ("\n" if depth == 128 else ""), targets


def stream(body):
    req = Request("http://127.0.0.1:8080/v1/chat/completions", data=json.dumps(body).encode(),
                  headers={"Content-Type": "application/json"})
    start = time.monotonic()
    ttft = None
    calls, chunks, timings = {}, [], {}
    finish = None
    with urlopen(req, timeout=1200) as response:
        for line in response:
            if not line.startswith(b"data: "):
                continue
            data = line[6:].strip()
            if data == b"[DONE]":
                break
            event = json.loads(data)
            timings = event.get("timings") or timings
            for choice in event.get("choices", []):
                delta = choice.get("delta", {})
                text = delta.get("content") or ""
                if text:
                    chunks.append(text)
                for part in delta.get("tool_calls", []):
                    call = calls.setdefault(part["index"], {"id": "", "type": "function",
                                                           "function": {"name": "", "arguments": ""}})
                    if part.get("id"):
                        call["id"] = part["id"]
                    for field in ("name", "arguments"):
                        call["function"][field] += part.get("function", {}).get(field) or ""
                if ttft is None and (text or any(c["function"]["name"] or c["function"]["arguments"]
                                                 for c in calls.values())):
                    ttft = time.monotonic() - start
                finish = choice.get("finish_reason") or finish
    if ttft is None or not finish or not timings:
        raise RuntimeError("Incomplete streamed response")
    print(json.dumps({"ttft_s": ttft, "wall_s": time.monotonic() - start, "timings": timings}))
    return list(calls.values()), "".join(chunks), finish, timings


def run(depth):
    text, targets = fixture(depth)
    record = {"type": "object", "properties": {"key": {"type": "string"}, "checksum": {"type": "string"}},
              "required": ["key", "checksum"], "additionalProperties": False}
    schema = {"type": "object", "properties": {"records": {"type": "array", "items": record}},
              "required": ["records"], "additionalProperties": False}
    tool = {"type": "function", "function": {"name": "report_checksums",
            "description": "Submit checksums extracted from the provided registry.", "parameters": schema}}
    messages = [{"role": "system", "content": "You are a precise coding agent. Follow the task and use tools as requested."},
                {"role": "user", "content": text}]
    body = {"model": "qwen4-35b-a3b", "messages": messages, "tools": [tool], "tool_choice": "auto",
            "temperature": 0, "max_tokens": 384, "chat_template_kwargs": {"enable_thinking": False},
            "stream": True, "stream_options": {"include_usage": True}}
    calls, _, finish, timings = stream(body)
    if timings["cache_n"] or timings["prompt_n"] != {128: 130305, 256: 260679}[depth]:
        raise ValueError("Unexpected cold prompt count or cache hit; check model, context and server restart")
    if finish != "tool_calls" or len(calls) != 1:
        raise ValueError("Expected one tool call")
    fn = calls[0]["function"]
    if fn["name"] != "report_checksums" or json.loads(fn["arguments"]) != {"records": targets}:
        raise ValueError("Incorrect checksum retrieval")
    messages.extend([
        {"role": "assistant", "content": None, "tool_calls": calls},
        {"role": "tool", "tool_call_id": calls[0]["id"], "content": "Checksums received and recorded successfully."},
        {"role": "user", "content": (
            "Write a short complete Python function lookup_checksums(registry, keys). registry is an iterable of "
            "strings such as ['# mod_a checksum=ab12 enabled=true', '# mod_b checksum=cd34 enabled=true']. "
            "Return checksums in keys order: keys ['mod_b','mod_a'] must yield ['cd34','ab12']; missing keys must "
            "raise KeyError. The standalone # is its own token, not the key. Return code only, no comments or docstring.")},
    ])
    body["max_tokens"] = 480
    calls, code, finish, _ = stream(body)
    if finish != "stop" or calls or not code.strip():
        raise ValueError("Expected a completed code response")
    print(code)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("depth", type=int, choices=(128, 256))
    run(parser.parse_args().depth)
```

</details>
