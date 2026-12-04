#!/usr/bin/env python3
"""Render the Qwen4-35B-A3B chat template with jinja2 for the cases in src/chat.rs qwen4_tests.
usage: python3 -I render_template.py chat_template.jinja
The template is the GGUF's tokenizer.chat_template. It uses the `generation` tag of transformers, which renders its body."""
import json, sys, jinja2
from jinja2 import nodes
from jinja2.ext import Extension

class Generation(Extension):
    tags = {"generation"}
    def parse(self, parser):
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(["name:endgeneration"], drop_needle=True)
        return nodes.CallBlock(self.call_method("_run"), [], [], body).set_lineno(lineno)
    def _run(self, caller):
        return caller()

def raise_exception(m): raise Exception(m)
# A chat prompt is plain text, not HTML: escaping would change the tokens the model sees.
env = jinja2.Environment(extensions=[Generation], autoescape=False)  # nosec B701
env.globals["raise_exception"] = raise_exception
# transformers' tojson: json.dumps without ASCII escaping or key sorting
env.filters["tojson"] = lambda v, **kw: json.dumps(v, ensure_ascii=False)
t = env.from_string(open(sys.argv[1]).read())

tool = {"type": "function", "function": {"name": "get_weather", "description": "Get the weather for a city.", "parameters": {
    "type": "object", "properties": {"city": {"type": "string", "description": "City name"}, "days": {"type": "integer", "description": "Days ahead"}},
    "required": ["city"]}}}
call = {"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": {"city": "Paris", "days": 3}}}
u = lambda c: {"role": "user", "content": c}
four = [{"role": "system", "content": "Be brief."}, u("Hi"), {"role": "assistant", "content": "Hello.", "reasoning_content": "greet"}, u("Bye")]
cases = [
    ("plain_think", dict(messages=[u("Hi")], enable_thinking=True)),
    ("plain_nothink", dict(messages=[u("Hi")], enable_thinking=False)),
    ("history_drop", dict(messages=four, enable_thinking=True, preserve_thinking=False)),
    ("history_keep", dict(messages=four, enable_thinking=True, preserve_thinking=True)),
    ("tools", dict(messages=[u("Weather in Paris?"), {"role": "assistant", "content": "", "tool_calls": [call]},
                             {"role": "tool", "tool_call_id": "call_1", "content": "Sunny, 21C"}], tools=[tool], enable_thinking=True)),
    ("effort_low", dict(messages=[u("Hi")], reasoning_effort="low")),
    ("effort_xhigh", dict(messages=[u("Hi")], enable_thinking=True, reasoning_effort="xhigh")),
    ("effort_off", dict(messages=[u("Hi")], reasoning_effort="off")),
    ("effort_off_nothink", dict(messages=[u("Hi")], enable_thinking=False, reasoning_effort="off")),
    ("error_off_think", dict(messages=[u("Hi")], enable_thinking=True, reasoning_effort="off")),
    ("error_low_nothink", dict(messages=[u("Hi")], enable_thinking=False, reasoning_effort="low")),
    ("error_medium", dict(messages=[u("Hi")], reasoning_effort="medium")),
]
for name, kw in cases:
    try:
        print(name, json.dumps(t.render(add_generation_prompt=True, **kw), ensure_ascii=False))
    except Exception as e:
        print(name, "raises:", e)
