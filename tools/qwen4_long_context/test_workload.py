import hashlib
from contextlib import nullcontext
import json
import subprocess
import unittest
from unittest.mock import Mock, patch

from check_code import check
from run import monitor
from workload import make_request, stream


class WorkloadTests(unittest.TestCase):
    def test_successful_poll_records_one_complete_sample(self):
        stop = Mock()
        stop.is_set.side_effect = [False, True]
        counters = subprocess.CompletedProcess([], 0, stdout='{"working_set_bytes": 123}')
        gpu = subprocess.CompletedProcess([], 0, stdout="320 MiB, 11680 MiB, 900 MHz, 5000 MHz, 40 W\n")
        samples = []
        with patch("run.subprocess.run", side_effect=[counters, gpu]):
            monitor(123, samples, stop, "pwsh", "nvidia-smi")
        self.assertEqual(samples, [{"working_set_bytes": 123, "seconds_from_first_sample": 0.0,
                                    "nvidia_smi": gpu.stdout.strip()}])

    def test_counter_failure_records_one_error_and_skips_gpu_query(self):
        stop = Mock()
        stop.is_set.side_effect = [False, True]
        samples = []
        with patch("run.subprocess.run", side_effect=OSError("counters unavailable")) as launch:
            monitor(123, samples, stop, "pwsh", "nvidia-smi")
        launch.assert_called_once()
        self.assertEqual(launch.call_args.args[0][0], "pwsh")
        self.assertEqual(samples, [{"error": "counters unavailable"}])

    def test_gpu_timeout_keeps_memory_and_error_in_one_sample(self):
        stop = Mock()
        stop.is_set.side_effect = [False, True]
        timeout = subprocess.TimeoutExpired("nvidia-smi", 15)
        counters = subprocess.CompletedProcess([], 0, stdout='{"working_set_bytes": 123}')
        samples = []
        with patch("run.subprocess.run", side_effect=[counters, timeout]):
            monitor(123, samples, stop, "pwsh", "nvidia-smi")
        self.assertEqual(samples, [{"working_set_bytes": 123, "seconds_from_first_sample": 0.0,
                                    "error": str(timeout)}])

    def test_text_sent_to_server(self):
        hashes = {
            64: "058ffd475e8fa01db5b0edf081bafdb5d40dd40363293c2882a897fbe03de0df",
            128: "7732b60fc5781f493dd05f0ee7f89916e7dbde4f08eee7b229ea1ebb865f1253",
            256: "8eba04598598fb686ca822efdb88ab695be7164db0a8b80117f9c867d816ba34",
            512: "d62fb674ee8739ebe7b15aaf73a3804321849ea3e8a77dcd256d1b0c84d1ebb7",
        }
        for depth, expected in hashes.items():
            with self.subTest(depth=depth):
                body, _ = make_request(depth)
                text = body["messages"][1]["content"]
                self.assertEqual(hashlib.sha256(text.encode()).hexdigest(), expected)

    def test_ttft_waits_for_visible_delta_and_preserves_trailing_timings(self):
        events = [
            {"choices": [{"delta": {"role": "assistant"}}]},
            {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "call1", "function": {"name": "report_"}}]}}]},
            {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"name": "checksums", "arguments": "{}"}}]},
                          "finish_reason": "tool_calls"}]},
            {"choices": [], "timings": {"cache_n": 0}, "usage": {"prompt_tokens": 10}},
        ]
        clock = [10]

        def lines():
            for timestamp, event in zip([12, 14, 16, 18], events):
                clock[0] = timestamp
                yield ("data: " + json.dumps(event) + "\n").encode()
            clock[0] = 19
            yield b"data: [DONE]\n"

        with patch("workload.local_response", return_value=nullcontext(lines())), \
             patch("workload.time.monotonic", side_effect=lambda: clock[0]):
            result = stream(18989, {})
        self.assertEqual(result["ttft_seconds"], 4)
        self.assertEqual(result["wall_seconds"], 9)
        self.assertEqual(result["tool_calls"][0]["function"], {"name": "report_checksums", "arguments": "{}"})
        self.assertEqual(result["usage"]["prompt_tokens"], 10)

    def test_wrong_lookup_and_unsupported_calls_fail_the_function_check(self):
        for body in ("return []", "return print(registry)"):
            with self.subTest(body=body), self.assertRaises(ValueError):
                check({"finish": "stop", "tool_calls": [], "content": "def lookup_checksums(registry, keys):\n    " + body})

    def test_explicit_key_error_and_ordered_duplicates(self):
        code = """def lookup_checksums(registry, keys):
    checksums = {}
    for line in registry:
        fields = line.split()
        checksums[fields[1]] = fields[2].split('=', 1)[1]
    answer = []
    for key in keys:
        if key not in checksums:
            raise KeyError('unknown key')
        answer.append(checksums[key])
    return answer
"""
        check({"finish": "stop", "tool_calls": [], "content": code})

        revised = f"```python\n{code}\n```\n\nCorrected:\n\n```python\n{code}\n```"
        with self.assertRaisesRegex(ValueError, "one code block"):
            check({"finish": "stop", "tool_calls": [], "content": revised})


if __name__ == "__main__":
    unittest.main()
