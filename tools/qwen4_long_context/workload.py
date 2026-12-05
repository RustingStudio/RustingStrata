"""Deterministic two-turn Qwen4 workload and streaming latency measurements."""

import hashlib
from contextlib import contextmanager
from http.client import HTTPConnection
import json
import time

# K denotes 1024 positions. The record count leaves room for the tool and code turns.
# (key prefix, checksum salt, number of records, expected rendered input tokens)
FIXTURES = {
    64: ("entry", "64k:", 2532, 64226),
    128: ("mod", "strata-fixture-", 5163, 130305),
    256: ("unit", "new256:", 10340, 260679),
    512: ("entry", "512k:", 20741, 522606),
}

CODE_PROMPT = (
    "Write a short complete Python function lookup_checksums(registry, keys). registry is an iterable of "
    "strings such as ['# mod_a checksum=ab12 enabled=true', '# mod_b checksum=cd34 enabled=true']. "
    "Return checksums in keys order: keys ['mod_b','mod_a'] must yield ['cd34','ab12']; missing keys must "
    "raise KeyError. The standalone # is its own token, not the key. Return code only, no comments or docstring."
)


def make_request(depth):
    prefix, salt, count, _ = FIXTURES[depth]
    records = [
        {"key": f"{prefix}_{i:05}", "checksum": hashlib.sha256(f"{salt}{i}".encode()).hexdigest()[:14]}
        for i in range(count)
    ]
    targets = [records[i] for i in (17, count // 2, count - 23)]
    keys = ", ".join(item["key"] for item in targets)
    text = ("You are reviewing a Python deployment registry. Each line is a record containing "
            "an identifier and its immutable checksum.\n\n")
    text += "".join("# {key} checksum={checksum} enabled=true\n".format(**r) for r in records)
    text += (f"\nTask: locate the checksums for {keys}. Call report_checksums with records in that order, "
             "using each exact key and checksum. Return the requested tool call only.")
    if depth == 128:
        text += "\n"
    record = {
        "type": "object", "properties": {"key": {"type": "string"}, "checksum": {"type": "string"}},
        "required": ["key", "checksum"], "additionalProperties": False,
    }
    tool = {"type": "function", "function": {
        "name": "report_checksums", "description": "Submit checksums extracted from the provided registry.",
        "parameters": {"type": "object", "properties": {"records": {"type": "array", "items": record}},
                       "required": ["records"], "additionalProperties": False},
    }}
    body = {
        "model": "qwen4-35b-a3b",
        "messages": [{"role": "system", "content": "You are a precise coding agent. Follow the task and use tools as requested."},
                     {"role": "user", "content": text}],
        "tools": [tool], "tool_choice": "auto", "temperature": 0, "max_tokens": 384,
        "chat_template_kwargs": {"enable_thinking": False}, "stream": True, "stream_options": {"include_usage": True},
    }
    return body, targets


def follow_up(body, calls):
    return {**body, "max_tokens": 480, "messages": [
        *body["messages"],
        {"role": "assistant", "content": None, "tool_calls": calls},
        {"role": "tool", "tool_call_id": calls[0]["id"], "content": "Checksums received and recorded successfully."},
        {"role": "user", "content": CODE_PROMPT},
    ]}


@contextmanager
def local_response(port, path, payload=None):
    # A controlled run talks directly to its own server. Ignore HTTP proxies and redirects.
    connection = HTTPConnection("127.0.0.1", port, timeout=3600 if payload is not None else 10)
    try:
        connection.request("GET" if payload is None else "POST", path, body=payload,
                           headers={"Content-Type": "application/json"} if payload is not None else {})
        with connection.getresponse() as response:
            if response.status != 200:
                raise RuntimeError(f"Local server returned HTTP {response.status}: {response.read(512)!r}")
            yield response
    finally:
        connection.close()


def stream(port, body):
    payload = json.dumps(body).encode()
    start = time.monotonic()
    ttft = None
    calls, chunks = {}, []
    finish, timings, usage = None, None, None
    with local_response(port, "/v1/chat/completions", payload) as response:
        for line in response:
            if not line.startswith(b"data: "):
                continue
            data = line[6:].strip()
            if data == b"[DONE]":
                break
            event = json.loads(data)
            timings = event.get("timings") or timings
            usage = event.get("usage") or usage
            for choice in event.get("choices", []):
                delta = choice.get("delta", {})
                text = delta.get("content") or ""
                if text:
                    chunks.append(text)
                visible = bool(text)
                for part in delta.get("tool_calls", []):
                    call = calls.setdefault(part["index"], {"id": "", "type": "function",
                                                           "function": {"name": "", "arguments": ""}})
                    if part.get("id"):
                        call["id"] = part["id"]
                    for field in ("name", "arguments"):
                        fragment = part.get("function", {}).get(field) or ""
                        call["function"][field] += fragment
                        visible = visible or bool(fragment)
                if visible and ttft is None:
                    ttft = time.monotonic() - start
                finish = choice.get("finish_reason") or finish
    if ttft is None or not finish or not timings or not usage:
        raise ValueError("Incomplete streamed response")
    return {"ttft_seconds": ttft, "wall_seconds": time.monotonic() - start, "finish": finish,
            "tool_calls": list(calls.values()), "content": "".join(chunks), "usage": usage, "timings": timings}


def check_tool(first, depth, targets):
    expected = FIXTURES[depth][3]
    if (first["timings"]["cache_n"] != 0 or first["timings"]["prompt_n"] != expected
            or first["usage"]["prompt_tokens"] != expected):
        raise ValueError(f"Expected a cold first request of {expected} tokens")
    calls = first["tool_calls"]
    if first["finish"] != "tool_calls" or len(calls) != 1:
        raise ValueError("Expected one completed tool call")
    fn = calls[0]["function"]
    if fn["name"] != "report_checksums" or json.loads(fn["arguments"]) != {"records": targets}:
        raise ValueError("Incorrect checksum retrieval")


def check_reuse(first, second):
    cached = second["timings"]["cache_n"]
    usage = second["usage"]
    if (cached != usage["prompt_tokens_details"]["cached_tokens"]
            or cached + second["timings"]["prompt_n"] != usage["prompt_tokens"]):
        raise ValueError("Inconsistent cache and prompt counters")
    if cached < 0.99 * first["usage"]["prompt_tokens"]:
        raise ValueError(f"Expected reuse of the previous prompt; got {cached} cached tokens")
