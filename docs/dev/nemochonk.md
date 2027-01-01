# NemoChonk Nano precision and GPU tuning

Start with the [fast mode guide](../MODELS.md#gpu-paths-fast-mode). Set `MODEL`
to the local GGUF path before running these comparisons.

## Weight precision

- A BF16 matrix outside the routed experts whose values all lie on an FP8 grid (each block of 32 values an E4M3 value
  times one power of two) is repacked at load as MXFP8, 33 bytes a block instead of 64, bit-exact or not at all; a
  matrix with one block off the grid stays BF16. With `STRATA_VERBOSE=1` a line gives the count and sizes. On the CPU,
  Vulkan and HIP (CUDA has no MXFP8 kernels); `STRATA_NEMO_NOFP8=1` turns it off.
- The published BF16 weights are off that grid. `STRATA_NEMO_FP8=1` rounds the matrices for which the original
  checkpoint gives FP8 block scales (attention, indexer queries, shared experts, dense FFN, MTP projection), with the same
  scales. `STRATA_NEMO_FP8=2` also rounds the projections of the recurrent layers and the output head, for which it gives
  none: an approximation. The load prints the bytes saved. On 3 x 4096 wikitext tokens perplexity against BF16 stayed within
  0.005 (7.758); the top token agreed in 97.6 % (`1`) and 96.1 % (`2`) of the positions, 99.0 % without rounding.

## GPU execution

On CUDA, `STRATA_NEMO_CUDA_MOE=1` runs the clamped squared ReLU between the expert projections on the GPU.
It also enables grouped GPU experts for prompt chunks. GPU rounding can change the selected tokens.
The default keeps the original routing and activation behavior and skips unsupported GPU work.
CUDA attention stays on the host by default.

Set `STRATA_NEMO_FAST=1` to try the faster paths on CUDA, Vulkan or HIP. CUDA and Vulkan can keep the prompt
streams on the card. For HIP and Vulkan details see [GPU paths](internals.md#nemochonk-nano-gpu-paths). Fast mode favors prompt experts used
more than four times when filling the GPU cache. A prompt chunk's experts run in one call instead of
192 MB groups: the ones not in VRAM stream through three 64 MB slots, with the
same results. During decode, resident experts use grouped
matrix-vector products when their addresses fit the kernel. CUDA keeps prompt chunks of up to 8192 tokens on the GPU when the weights and scratch fit.
On Ampere and newer cards it uses tensor cores for the 16 query heads and splits long-context decode
attention across groups of 128 keys. The CPU can start work on missing experts during the GPU mixer.
For CUDA chunks of at least 2048 tokens the engine requests the next layer's missing expert pages
in the background unless the weights are preloaded or in the arena. Set `STRATA_DS_NOPREFETCH=1` to skip this.
Use `--chunk 1024` to leave more room for cached experts on smaller cards. `STRATA_NEMO_NOGDP=1` keeps
the recurrent state on the CPU. These changes can alter token choices. Leave fast mode unset for baseline comparisons.

On Ampere and newer CUDA devices, add `STRATA_NEMO_WY=1` to fast mode to process the recurrent
scan in 16-token blocks. The scan uses BF16 tensor cores with FP32 state and reuses the convolution
input buffer for scratch. Chunks shorter than 128 tokens keep the direct scan. This option also
combines squared ReLU and Q8 packing for eligible expert down projections. With `STRATA_CUDA_BLAS=1`
the dense IQ3_S and IQ3_XXS projections can use cuBLAS from 2048 tokens, with 128 MiB of scratch
plus library overhead. These options change rounding and can change greedy tokens.
`--llama-numerics` disables both.

For a long-running single-GPU CUDA process, `STRATA_NEMO_PIN_MIB` sets an optional budget in MiB
for a pinned copy of off-card experts. Leave it unset for short runs. In fast mode the first grouped
prompt pays the copy cost after routing has populated the GPU cache. The engine packs complete layers
up to the budget, checking for 3 GiB of available system RAM beyond each allocation. The driver can
refuse an allocation. Pinned pages stay in RAM until the model is dropped.

Once any layer is packed, the engine keeps the current GPU placement and stops promoting or reseeding
experts. An expert removed to make room for a growing context can still fall back to the file.
Packed layers group adjacent uploads and default to `STRATA_NEMO_CPUMIN=0` for prefill. CPU decode can
also read the pinned copy. This can change token choices and slow decode when later prompts use
different experts. Do not combine this option with a host arena.

Past 2,048 keys, fast mode can run Nano's indexer and sparse attention on the GPU.
Each query scores only the keys it can see. The best 2,048 positions are kept in sequence order,
with earlier positions winning ties. Each attention layer keeps a GPU copy of its key, value and
indexer rows. When decode updates the cache on the GPU, the host reads back new rows as needed.
The GPU path handles Nano's 16 attention heads of width 256 and four index heads of width 128,
up to 32,768 keys, 1,024 queries per chunk and 16,777,216 query-key pairs per chunk. Larger shapes
or insufficient device memory use CPU attention. On CUDA, Vulkan and HIP these limits apply only
outside the [prompt path on the card](../MODELS.md#gpu-paths-fast-mode), and on Vulkan chunks of 16 queries or more are scored on
cooperative matrices. Set `STRATA_NEMO_NOGPUATT=1` to disable this path.

```bash
STRATA_NEMO_FAST=1 rustingstrata bench --backend cuda --model "$MODEL" --ctx 9216 --pp 256,2048,4096,8192 --tg 65 --reps 2 --threads 6
STRATA_NEMO_FAST=1 rustingstrata bench --backend vulkan --model "$MODEL" --ctx 9216 --pp 256,2048,4096,8192 --tg 65 --reps 2 --threads 6
```

## Quality checks

`perplexity` scores NemoChonk on the tokens `llama-perplexity` scores: BOS in front of the text and in place of each
chunk's first token. `llama-perplexity --kl-divergence --kl-divergence-base FILE` reads its `--kld-base` file and
compares llama.cpp's logits with this engine's over whole distributions. How far the output is from Mistral's
original model, and how to measure it, is in [comparisons.md](../results/comparisons.md#quality-vs-the-original-model-nemochonk-nano).

`score` on 48 teacher-forced tokens after a 1024-token prompt gives the CPU's top token 48 times out of 48 with the
prompt-chunk path (47 of 48 with the CPU path for the recurrent layers and attention); the mean gap of the top token's
log-probability to the CPU is 0.033 against 0.028. `STRATA_NEMO_CPUMIN` moves a few experts' arithmetic from the
GPU to the CPU, which flips near-ties in greedy text (at 28 and 32 on one prompt), so a text compared across settings
is not a regression test.
