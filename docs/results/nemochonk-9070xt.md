# NemoChonk Nano on an RX 9070 XT

Q4_K_M and MXFP4 files on an RX 9070 XT (16 GB), 64 tokens generated, mean of two runs unless stated. The flags and
the mechanism are in [dev/nemochonk.md](../dev/nemochonk.md#gpu-paths-fast-mode) and
[dev/internals.md](../dev/internals.md#nemochonk-nano-gpu-paths).

## Vulkan, `--vram-margin 2048`

A prompt of 512 tokens prefills at 189 tok/s and decodes at 21; a prompt of 2048 tokens prefills at 186 and decodes at
15.5 (226 and 16.5 with `STRATA_VK_GFX_QUEUE=1`, the graphics queue family: on AMD the default is a compute-only family
so that a long prefill does not hold back the desktop, and this workload runs about 18% slower there). With the
recurrent layers and the attention of a chunk on the CPU, and a chunk of 256 tokens, the same prompts prefilled at 55
and 54 tok/s. What is left of a 1024-token chunk is the experts: the ones not in VRAM stream through PCIe once a chunk,
2 s of its 4.5 s at the link's 12 GB/s on the test machine's PCIe 3.0 x16.

## HIP, `--gpu --pp 512 --tg 64 --vram-margin 3000`

Prefill 230 tok/s and decode 26.5 with `STRATA_MLOCK_EXPERTS=1` and the arenas on, against Vulkan's 186.7 and 24.5
with the same file and flags. `hipMalloc` rounds every allocation up to 2 MiB; the shared-chunk arenas (64 MiB for the
expert cache, 64 MiB for the dense matrices, 4 MiB for the per-layer vectors; `STRATA_DS_ARENA=0` goes back to one
allocation each on HIP, Vulkan unchanged) removed most of the unused budget. Prefill follows the unused budget rather
than the slot count; a residual cause is not found. The arenas change nothing a kernel computes:
`STRATA_NEMO_CHECK_DEV=1` gives the same logit differences with them on and off.

The MXFP4 file runs on HIP too: on AtomicChat's MXFP4_MOE build (one run each) HIP prefills 85.1 tok/s and decodes 15.8
against Vulkan's 176.3 and 18.9. `score` on the Rome prompt gives the same top token " Rome" on both (-0.0078 against
-0.0074 and the CPU's -0.0087). With `STRATA_MLOCK_EXPERTS=1` and a model that fits in RAM, HIP also registers
NemoChonk's expert pages with the device at load (2 s for 46 GB), so an expert is copied to the card from the mapped
file and not through a host buffer.

On the RX 9070 XT with the ggml-org MXFP4 file and its MTP head, `STRATA_NEMO_CHUNK=2048 STRATA_NEMO_FAST=1
STRATA_NEMO_CPUMIN=24` decodes 28-29 tok/s after 512 tokens and prefills 3000-token prompts at 229-231 tok/s.

## Parity against the CPU forward

The CPU forward agrees with llama.cpp to quantization noise. The GPU paths are compared with the CPU: on a
random-token input the logprob gap to the CPU run is the same (0.12 mean) for every GPU path of this engine, the older
projection-only one included, because the GPU GEMVs quantize their activations to 8 bits. On the MXFP4 file the Vulkan
run and the CPU run (`STRATA_DS_GPU=0`) of `score` agree on the Rome prompt: top token " Rome" at log-probability
-0.0077 against -0.0079, the same top 5, logits within 1.4% of the largest (prefill) and 1.6% (a decode token on the
device path). `STRATA_NEMO_CHECK_GDP=1` and `STRATA_NEMO_CHECK_DEV=1` run each recurrent layer, and each decode token,
on the host path as well and print the difference.

`score` on 48 teacher-forced tokens after a 1024-token prompt gives the CPU's top token 48 times out of 48 with the
prompt-chunk path (47 of 48 with the CPU path for the recurrent layers and attention); the mean gap of the top token's
log-probability to the CPU is 0.033 against 0.028. `STRATA_NEMO_CPUMIN` moves a few experts' arithmetic from the GPU to
the CPU, which flips near-ties in greedy text (at 28 and 32 on one prompt), so a text compared across settings is not a
regression test.

## The Rome prompt

    echo '{"prompt":[1,2599,9056,1398,10188,1460,13125,1046,1879,9056,1398,26048,1460,19639,1046,1879,9056,1398,36096,1460],"continuation":[1]}' > rome.json
    rustingstrata score --backend vulkan --model NemoChonk-Nano-95B-A7B-Preview-MXFP4-BF16.gguf --input rome.json
    STRATA_DS_GPU=0 rustingstrata score --model NemoChonk-Nano-95B-A7B-Preview-MXFP4-BF16.gguf --input rome.json