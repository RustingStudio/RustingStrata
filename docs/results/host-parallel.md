# `--parallel` on an RTX 3060

One RTX 3060 12 GB, the numbers behind [HOSTING.md](../HOSTING.md#parallel-requests). Qwen3.6-35B-A3B Q2_K_XL unless
stated; short prompts and 200-token replies, all requests sent at once.

## `--ctx` against the expert cache

`--parallel 4`, 4 short requests at once:

| `--ctx` | `--kv` | KV for 4 slots | Resident experts | Total |
|---|---|---|---|---|
| 16384 | f16 | 1280 MB | 6876 of 10240 | 160 tok/s |
| 32768 | f16 | 2560 MB | 5567 | 114 tok/s |
| 32768 | q8 | 1360 MB | 6779 | 154 tok/s |

`--kv q8` is about 6 % slower to decode and 14 % slower to prefill at 32K of actual context. Greedy output can differ
from `--kv f16` at near ties.

## A model bigger than RAM

Qwen4-35B-A3B Q5_K_M (44 GB file) on the 12 GB GPU and 30 GB of RAM, `--parallel 16 --ctx 4096 --kv q8`, 2266 of 10240
experts on the GPU, 256-token replies, best of 2 runs:

| Requests | Total | Each request |
|---|---|---|
| 1 | 44 tok/s | 45 tok/s |
| 2 | 62 tok/s | 31 tok/s |
| 4 | 73 tok/s | 18 tok/s |
| 8 | 72 tok/s | 9 tok/s |
| 16 | 67 tok/s | 4 tok/s |

Qwen3-Next-80B-A3B IQ1_S on the same card (9199 of 24576 experts resident with 4 slots), 4 requests: 56.5 tok/s with
`--parallel 1`, 77.5 tok/s with `--parallel 4`.

## `--chunk` against the pause of a stream

A 10K-token prompt arriving while 3 requests stream, `--parallel 4`:

| `--chunk` | Longest pause of a stream | First token of the long prompt |
|---|---|---|
| 4096 (calibrated) | 2.2 s | 10.2 s |
| 1024 | 0.7 s | 13.9 s |
| 512 | 0.4 s | 16.4 s |

Prefilled in one piece the same prompt took 6.5 s to its first token, and the three streams stopped for all of it.