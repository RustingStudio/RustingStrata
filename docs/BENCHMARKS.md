# Benchmarks

Compare decode speed on the same weights. Open a row for the command, hardware,
prefill results and caveats. The reference PC has an RTX 3060 12 GB, Ryzen 5 7600X
and 32 GB RAM. Results vary with prompt length and available memory.

[Quality checks](results/comparisons.md#quality-vs-llamacpp-qwen36-35b-a3b-ud-q3_k_m) · [NemoChonk vs the original model](results/comparisons.md#quality-vs-the-original-model-nemochonk-nano) · [More measurements](results/README.md) · [Run your own comparison](dev/compare-engines.md)

| Model (file) | Decode, RustingStrata | Decode, llama.cpp | Other engine | Entry |
|---|---|---|---|---|
| Qwen3.6-35B-A3B UD-Q5_K_M, 4241-token prompt | 80.5 tok/s (75.1-82.0) | 64.4 (58.8-66.0) | - | [Details](results/comparisons.md#qwen36-35b-a3b-ud-q5_k_m) |
| Qwen3.6-35B-A3B UD-Q2_K_XL | 118.2 tok/s (113.4 after 4K) | 68.4 (66.5) | - | [Details](results/comparisons.md#qwen36-35b-a3b-ud-q2_k_xl) |
| Qwen3.6-35B-A3B UD-Q3_K_M, 6474-token prompt | 83.0 tok/s (108.0 with MTP) | 67.5 (101.1 with MTP) | PolyStrata 79.2 (113.3 with MTP) | [Details](results/comparisons.md#qwen36-35b-a3b-ud-q3_k_m-vs-polystrata) |
| Qwen4-35B-A3B UD-Q5_K_M (39.5 GB), 8k prompt | 67.5 tok/s (no MTP) | 43.9 (no MTP); as servers with MTP 61.1 vs 44.7 | - | [Details](results/comparisons.md#qwen4-35b-a3b-ud-q5_k_m) |
| Qwen3.8-Flash-Next GSQ-RCO IQ2_XS, 1262-token prompt | 33.0 tok/s (29.3-35.8) | 25.6 (23.2-26.9) | - | [Details](results/comparisons.md#qwen38-flash-next-gsq-rco-iq2_xs) |
| Qwen3.8-Flash-Next GSQ-RCO IQ3_XXS, 1.8k-token prompt (RTX 2080 SUPER) | 38.5 tok/s default, 41.5-43.1 opt-in | - | Strata 43.2 | [Details](results/comparisons.md#qwen38-flash-next-gsq-rco-iq3_xxs-rtx-2080-super) |
| GLM-5.3-Flash UD-Q2_K_XL (119 GB) | 1.35-1.57 tok/s | 0.57-0.62 | - | [Details](results/comparisons.md#glm-53-flash-ud-q2_k_xl-119-gb) |
| DeepSeek-V4.1-Flash IQ2_XXS (249 GB) | 2-3.6 tok/s | 0.3-1.5 | - | [Details](results/comparisons.md#deepseek-v41-flash-iq2_xxs-249-gb) |
| Inkling 2 Mini IQ4_NL (17.6 GB), 566-token prompt | 35.8 tok/s (35.6-36.1) | 31.1 (31.0-31.1) | - | [Details](results/comparisons.md#inkling-2-mini-against-llamacpp-as-servers-05k-to-32k-prompts) |
| Kolibri 1.1 Q4_K_M (43.4 GB), 561-token prompt | 33.4 tok/s (32.0-35.8) | 27.0 (9.7-34.8) | - | [Details](results/comparisons.md#kolibri-11-q4_k_m-434-gb) |
| GigaChat 4 37B-A4B Q4_K_M (23 GB), 0.7k prompt | 32.3 tok/s (24.0-40.2) | 37.2 (29.9-39.8) | - | [Details](results/comparisons.md#gigachat-4-37b-a4b-q4_k_m) |
| Ternary Bonsai 2 9B Q2_0 (2.6 GB), 512-token prompt | 77.3 tok/s (PTQ1_0 46.1) | 98.0 (no PTQ1_0) | - | [Details](results/comparisons.md#ternary-bonsai-2-ptq1_0-and-q2_0) |
| Recursive Flint 39.8B UD-Q5_K_XL, 4102-token prompt | 64.6 tok/s (63.8-65.6) | 48.6 (47.5-49.3) | - | [Details](results/comparisons.md#recursive-flint-398b-ud-q5_k_xl) |

## Rules for every entry

- Same machine, same GGUF file, same prompt length, greedy decoding, one session. Each entry names its machine.
- llama.cpp is tuned for the file (`-ncmoe`, `-ub`, flash attention). The setting is written next to the number.
- A number that moves with the page cache, thermals or the text (MTP) is a range, with the caveat below it.
- An entry that was not measured side by side says so.

Reference machine unless stated: RTX 3060 12 GB, Ryzen 5 7600X, 32 GB RAM.

Server method, for the entries that name it: both engines run as servers and answer the same streamed
`/v1/chat/completions` request with 128 reply tokens, greedy. Prefill is the prompt tokens over the time to the first
token. Decode is the other 127 tokens over the rest. Each server first answers one request that is not counted.
