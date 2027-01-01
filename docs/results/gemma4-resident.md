# Gemma 4 resident decode on an RX 9070 XT

`STRATA_G4_RESIDENT=1` measurements on an RX 9070 XT (16 GB), `gemma-4-26B-A4B-it-UD-Q4_K_M.gguf`, greedy.
The mode itself, its flags and its limits are in [MODELS.md](../MODELS.md#run-the-whole-model-on-the-card-experimental);
how the resident path is built is in [dev/gemma4-resident-plan.md](../dev/gemma4-resident-plan.md).

## What the build measured while it was built

- Speed on Vulkan, decode, `STRATA_G4_LAYERS=N`: 1 layer 2.0 ms, 6 layers 3.4 ms, 12 layers 5.1 ms, 18 layers 6.7 ms.
  That is about 1.7 ms fixed (embedding upload, logits matvec, softcap, 1 MB readback) and 0.28 ms a layer; the old path
  at 6 layers took 9.2 ms.
- Accuracy of the first working layer loop, 6 layers and 27 tokens, hidden-state relative L2 against the CPU forward:
  the resident path and the older per-matvec GPU path both 2-3% (activation quantization; 5% on the expert sum) and
  equal to each other at every layer checked.
- Full model, 32 tokens teacher-forced with the old path's ids: logits 5.0% relative L2 against the CPU forward, as the
  old path. Top-1 agreed with the old path on 31 of 32 steps (Vulkan and HIP) and with the CPU forward on 32 (Vulkan)
  and 30 (HIP); the flips sit where the top two are within 0.9 nats, and the old path flips against the CPU forward on
  one step too. All experts in slots give the bits of the whole-tensor path; at 41% and 0% in slots, per layer at most
  1.2% mean relative L2 against the all-resident path.
- The batched prefill against the one-token resident prompt: hidden states drift (l_out 2% at layer 5, 10-15% at layers
  17-29), top-1 of 32 forced decode steps 27-32 of 32. Every expert staged (`STRATA_EXPERT_MB=0`) gives the bits of the
  default pool at all 150 trace points over 352 prompt rows.
- The prefill scratch costs about 100 expert slots and 0.2-0.3 ms/token: HIP 11.4-11.6 ms against 11.2-11.3 with
  `STRATA_G4_CHUNK=1`, Vulkan 11.8-12.0 against 11.5-11.7. With no profile at all decode is 13.5 ms (Vulkan) and 13.9
  (HIP) with 93% of picks in VRAM and about 600 swaps in 0.24 s, the longest adapt 31 ms against 7-9 ms with a profile.
- The MTP drafter against llama.cpp on a fixed text: the first draft is the same on 97 to 98 of 100 positions, past the
  window on 80 of 80. The prompt is slower only by the experts that lost their slot.
- Peak VRAM 13.2 GB of 16.3, so 3.1 GB free on both backends. One early Vulkan run measured 25.7 ms and one first prefill
  measured 339 tok/s with a new binary; neither was reproduced.

## Speed and accuracy

`--vram-margin 512`, two runs per backend:

| | Resident | Host path (no `STRATA_G4_RESIDENT`) |
|---|---|---|
| Decode, 128 tokens | 11.4-11.7 ms/token | 32.6 ms (HIP), 37.6 ms (Vulkan) |
| Prefill, 2388 tokens | 1572-1578 tok/s (HIP), 1737-1740 tok/s (Vulkan) | 104-107 tok/s one token at a time, 110-140 tok/s host chunks |
| Expert picks served from VRAM | 99.5-99.8% | |

## MTP drafts

`--vram-margin` 3072, 320 tokens a reply (about 1000 for the code edit), median of three runs in tok/s:

| | Vulkan: none | 1 draft | 2 drafts | HIP: none | 1 draft | 2 drafts |
|---|---|---|---|---|---|---|
| English prose | 66.7 | 85.1 | 87.2 | 64.0 | 78.3 | 82.7 |
| German prose | 70.5 | 83.4 | 92.2 | 71.5 | 78.5 | 87.2 |
| Code | 62.9 | 81.9 | 94.5 | 59.2 | 74.4 | 88.5 |
| Reasoning | 67.3 | 92.2 | 108.0 | 66.1 | 87.1 | 101.3 |
| Code edit | 75.0 | 112.1 | 135.4 | 76.8 | 106.4 | 127.1 |

## Parity against the CPU forward

The GPU paths follow the CPU forward closely at short contexts: 2-3% relative L2 per layer on the hidden state, from
activation quantization. After a 2388-token prompt the logits drift on every backend. Over 48 steps against the CPU
forward the mean relative L2 of the logits was 0.225 on HIP, 0.191 on Vulkan and 0.208 on HIP with WMMA off, and the
top token agreed on 90%, 94% and 96% of the steps. One position's logits can differ by 0.06-0.34 relative L2 depending
on rounding. The committed JSON is in [parity/](parity/).

With all experts resident, with and without the sliding-window ring (`STRATA_G4_SWA_FULL=1`), the logits equal the
non-ring build's bit for bit over a multi-K-token prompt.