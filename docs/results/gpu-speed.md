# GPU speed comparisons

[Supported GPUs](../SUPPORTED_GPUS.md)

## Measured speed

`rustingstrata bench` on `Qwen3.6-35B-A3B-UD-Q2_K_XL.gguf`, one campaign per card.
Compare numbers only within one row. Every model and the method are in
[BENCHMARKS.md](../BENCHMARKS.md).

| GPU | Backend | Prefill, pp 4096 (tok/s) | Decode (tok/s) | Decode with MTP (tok/s) |
| --- | --- | --- | --- | --- |
| RTX 3060 12 GB | CUDA | ~1570 | ~108 | |
| Tesla V100-SXM2 32 GB | CUDA | pp 512: 836 | 116 | |
| Tesla V100-SXM2 32 GB | Vulkan | ~1400 | ~110 | |
| A100-SXM4 80 GB | CUDA | 6203 | 174 | 280 with MTP 1 |
| A100-SXM4 80 GB | Vulkan | 5589 | 132 | 234 with MTP 2 |
| A30 24 GB | CUDA | 3544 | 132 | 193 with MTP 1 |
| A30 24 GB | Vulkan | 3326 | 104 | 162 with MTP 2 |
| L40S 48 GB | CUDA | 9030 | 213 | 407 with MTP 2 |
| L40S 48 GB | Vulkan | 8571 | 185 | 317 with MTP 2 |
| H100 NVL 94 GB | CUDA | 9131 | 246 | 498 with MTP 2 (H100 80 GB) |
| H100 NVL 94 GB | Vulkan | 6428 | 192 | 363 with MTP 2 (H100 80 GB) |
| Tesla P40 24 GB | CUDA | 857 | 36.0 | 52.5 with MTP 1 |

MTP runs were a later campaign than the first column, on the same cards.

- RTX 3060: MTP on, all but ~1% of expert reads hit the GPU cache.
- V100 CUDA: the bring-up run.
- A100 CUDA: MTP off, whole model in VRAM.
