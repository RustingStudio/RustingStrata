# Usage

Everything here applies to `rustingstrata chat`, `generate`, `bench` and `serve` unless noted. See the
[README](../README.md) for install and a quick start, and [HOSTING.md](HOSTING.md) for running a server for other people.

## Terminal

`rustingstrata interface` is a short set of questions in the terminal: the model (a numbered list of the last 10
models picked here, the last one first, then the models folder and the Hugging Face and llama.cpp caches; its last
row takes a path to one file, or to a folder whose models it then lists), the mode (chat in the terminal,
chat page in the browser, API server, speed test), GPU or CPU, which GPUs (every NVIDIA card by default; for other
cards type their numbers, such as 0,1), the context length and, for a server, the address.
Enter takes the default in brackets. It prints the command the answers make and runs it, so the command can be
copied for the next time. `--models-dir DIR` lists another folder.

On a terminal the engine's notes on stderr are dim, `warning` and `error` are coloured, and the terminal chats show
the prompt in colour and the reasoning dim. Output that goes to a pipe or a file has no escape codes; `NO_COLOR=1`
turns them off on a terminal too. A failed command prints one `error: ...` line and exits with status 1.

Inference and calibration keep timestamped speed logs by default. Pass `--pretty` to opt into the inline status and progress panel on a terminal. The panel is written to stderr, so generated model text on stdout is unchanged.

For inference, `--graph` (requires `--pretty`) adds side-by-side, four-row Braille graphs for prefill and decode speed. Each Braille character encodes two adjacent time samples. The history keeps up to 100 recent rates, with each graph capped at 50 characters wide and reduced to fit narrower terminals. Average and last-request text uses the full available terminal width independently of the graph width, and is shortened only when the terminal is too narrow to fit it.

The panel reports prefill and decode progress, sampled throughput and elapsed time. Prefill excludes cached prompt tokens and shows an ETA only when the amount of remaining work is known. Decode reports generated-token throughput without an ETA. Calibration uses a completion bar with percent, remaining sample count and ETA, then shows measured prefill/decode rates and draft acceptance for each sample.

Set `--status-interval` from `100ms` through `5s` (default `500ms` with `--pretty`, `2s` for the plain speed logs), or set `STRATA_STATUS_INTERVAL`; a command-line value takes precedence. Engine config objects accept `status_interval`, `pretty`, and `graph` keys.

Interactive chat and `generate` show live prefill while generated text streams to stdout; their completed decode rate is printed after the response. `serve` shows both phases live. With `serve --parallel`, the single panel reports aggregate rates and the number of active requests. When the server is idle, it stays visible with weighted average and last-request prefill/decode rates and available draft-acceptance and expert-hit summaries. The inline panel is disabled when stderr is not a terminal or `TERM=dumb`; the default timestamped logs remain available unless `--pretty` was selected.

`rustingstrata update` downloads the newest release from GitHub for Linux or Windows x86_64 and puts it in place of
the running binary; the old binary stays next to it as `rustingstrata.old` until the next update. `update --check`
only says whether a newer release is out. At start `serve` (and a double-clicked binary) asks GitHub once, with a
5 s limit, and prints one line if a newer release is out; `STRATA_NO_UPDATE_CHECK=1` turns that off. A binary built
from source is replaced by the release build too. A binary under `/usr/` or `/opt/` (the AUR package
`rustingstrata-bin`) or in winget's or Scoop's folders is left alone: `update` says to use the package manager.

## Chat page

`rustingstrata` with no arguments starts the server on http://127.0.0.1:8080 and opens a chat page. The page keeps chats in
the browser, downloads models from Hugging Face (settings; `HF_TOKEN` for gated repos), switches between the
models in the models folder (`%LOCALAPPDATA%\rusting_strata\models` on Windows, `~/.local/share/rusting_strata/models`
elsewhere, or `serve --models-dir`) and the GGUF files that the Hugging Face cache (`~/.cache/huggingface/hub`,
`HF_HUB_CACHE`, `HF_HOME`; `hf download` and llama.cpp `-hf`) and llama.cpp's cache (`~/.cache/llama.cpp`, `LLAMA_CACHE`)
already hold, loads a `.gguf` file from any other folder by its full path (settings, models;
`POST /api/load` with `"path"`, admin key only; the path is one the server sees, so in a container it is a path inside
the container), and shows context use, speed, totals, and CPU, memory and graphics memory use of
the server (status bar at the bottom; click it for details).

Messages can be edited and resent, deleted, regenerated, and a reply that stopped at the token limit or was stopped by
hand can be continued. Settings hold the sampler values (`temperature`, `top_p`, `top_k`, `seed`, stop strings, max
tokens; empty fields leave the server's flags in effect), named presets, instructions for one chat, and export of chats
as Markdown or JSON and import of a JSON export. The models tab also holds load options (`--ctx`, `--kv`, `--cache-ram`,
`--vram-margin`, `--mtp`, `--chunk`, `--parallel`, `--device`, `--auto-unload`): "apply and reload" loads the model again
with them, and they stay until the server restarts (`POST /api/load` takes them as `options`, admin key only: `parallel`,
`device` as a string such as `"0,1"`, `auto_unload` in seconds with 0 for never). `--threads` is not there: the thread
pool is made once, at the first load. For a GPU model with no calibration file the
page says so and offers "calibrate", which measures the model and loads it with the result (`POST /api/load` with
`"calibrate": true`). The accent color follows the loaded model's
family (Qwen purple, DeepSeek blue, Gemma multicolor, Flint and GLM gray, anything else green); "color theme" in the
connection and data tab picks one color by hand instead. Open the page with `#selftest` at the end of the address to run its
built-in checks.

### Tools (MCP)

The chat page can call the tools of Model Context Protocol servers. List the servers in a JSON file, in the format
other MCP clients use, and pass it with `--mcp <file>` (or `STRATA_MCP`; the default is `mcp.json` in the
`rusting_strata` folder that holds the default models folder):

    {"mcpServers": {
      "files": {"command": "npx", "args": ["-y", "@modelcontextprotocol/server-filesystem", "/home/me/notes"]},
      "docs":  {"url": "https://example.com/mcp", "headers": {"Authorization": "Bearer ..."}}
    }}

- Servers start when the page first asks for them. The tools tab in settings shows each server, its tools and why a
  server did not start; untick a server or a tool to keep it from the model. The `tools` switch beside `think`
  turns tools on for the replies.
- Each call waits for your answer unless "run tools without asking" is on. The same tab sets how many tool rounds one
  reply may take and how long a tool result may be.
- Only tools with text results. Resources, prompts, sampling and OAuth sign-in are not supported.
- Servers come only from the file: the page cannot add a command. The routes (`GET /api/mcp`, `POST /api/mcp/reload`,
  `POST /api/mcp/call`) need the admin key when keys are set; customer keys cannot use them. Without keys they answer
  only requests from the same computer that name it `localhost`, `127.0.0.1` or `[::1]` and carry no proxy header
  (`Forwarded`, `X-Forwarded-*`, `X-Real-IP`). Set `--api-key` to use tools from another machine, and always set it
  behind a reverse proxy or a tunnel: a proxy that adds no such header looks like a local browser.
- Tool definitions are part of the prompt. Many tools cost context and prefill time; switch off what a chat does not
  need.
- The model needs a chat template with tool calls (the Qwen families have one).
- API clients are not affected: `/v1/chat/completions` and `/v1/messages` take the client's own `tools` as before.
- `STRATA_MCP_TIMEOUT` (seconds, default 120) is how long one answer from a server may take.
- On Windows a command starts through `cmd /c` (for the `npx`/`uvx` shims); this path is not tested yet.

## Flags

- `--backend NAME` GPU backend: `cuda`, `vulkan` or `hip` (AMD cards through ROCm, one device per run, see [HIP.md](HIP.md)). Without it CUDA is used when it loads, else Vulkan.
- `--fast-cpu` (without `--gpu`) runs the CPU path with integer kernels instead of the F32 reference: activations
  are quantized to 8 bits (Q8_K) and dotted with the quantized weights directly, AVX2 where the machine has it.
  Compatible formats can share a Q8_K dot using integer codes and a scale and offset per weight group. Q1_0,
  PQ2_0, Q8_1, Q8_K, MXFP4 and TQ2_0 use the shared CPU path by default. Set `STRATA_CPU_SHARED_INT=1` to select it for
  the Q and IQ variants that also have dedicated kernels. The newly supported Q1_0, PQ2_0, Q8_1, Q8_K and MXFP4 formats are CPU-only.
  Formats without an integer kernel use a vectorized F32 dot. Batched prefill reuses unpacked
  weights across tokens without storing an expanded copy of the model. Logits can differ slightly from the reference, so greedy
  text can differ at a near tie. It is the mode to use on a machine without a usable GPU, including laptops whose
  integrated GPU is slower than their cores (on an i5-8365U with UHD 620, Qwen3.5 2B IQ4_XS decodes 7.6 tok/s on
  `--fast-cpu` and 2.5 tok/s on Vulkan). The prompt is prefilled 32 tokens at a time per layer, with the same
  result as feeding it token by token; Ternary Bonsai 2B Q2_0 on that CPU: prefill about 15 tok/s, decode about
  7.5 tok/s (`STRATA_CPU_PREFILL_CHUNK` sets the chunk). PTQ1_0 weights (Ternary Bonsai from PrismML) are copied at
  load to a 2-bit layout whose codes unpack with a shift and a mask, read in tiles of 8 rows when decoding and of 2 rows
  by 4 tokens when prefilling: Ternary Bonsai 2.5 27B on that CPU decodes 1.7 tok/s instead of 0.7 and prefills 2.5
  tok/s instead of 1.8. The copy is 34/28 of the file's size in RAM (6.3 GB for the 27B); `STRATA_PTQ1_REPACK=0` keeps
  the file's layout. For `qwen4exp`, tokens that route to the same expert share its weights during batched prefill.
  Models with multiple PLE layers and SenseNova-Loop (`sensenova_loop`) prefill token by token. A `--lora` adapter stays a run-time correction on this path, see
  [LORA.md](LORA.md). Applies to the Qwen-family forward; DeepSeek, GLM, Hy4, Inkling 2, Kolibri and Gemma 4 ignore it.
- `--ctx` KV cache size in tokens (default 4096). For Inkling 2, Hy4, GLM, DeepSeek, Kolibri and Gemma 4 it is the prompt plus reply limit instead, and the default is the context the model was trained on; their caches grow with the text.
- `--mtp [N]` speculative decoding with the model's draft head. Greedy tokens stay the same; sampling keeps its
  distribution. Needs a GGUF with an MTP head (for example the Qwen3.6-35B-A3B MTP files).
  Qwen3.8-Flash-Next (`qwen4exp`) takes its head from a companion file: `--mtp-model mtp-...-shared-Q8_0.gguf`.
  GigaChat 4 (`gigachat4`) drafts one token a step with the MTP block of its own file (`--mtp 1`, greedy decode on
  a GPU, not with a grammar). It is off by default; at a near tie the greedy output can differ from a run without it.
  Drafts only pay when most experts are in VRAM: on the 12 GB reference machine with the IQ2_XS file (CPU experts
  on most tokens) `--mtp 1` decodes slower than no drafts. With a `--device 0,1` split the head runs on the
  last device (EAGLE3 heads excepted: those decode without drafts on a split).
- `--draft-model PATH` speculative decoding with a separate draft model (needs `--gpu` and one stream, so not with
  `--parallel`). The target checks every drafted token, so a draft never decides a token; sampling keeps its
  distribution. As with `--mtp`, the batched check rounds differently from one-token decoding, so greedy output can
  differ from a run without drafts at a near tie. Two kinds of file work:
  - a DFlash or DFlash2 draft: a small block-diffusion model trained for one target model. It reads hidden states
    of the target and predicts a whole block of tokens in one pass; the target then checks the block in one
    batched pass and keeps the tokens that match. `--mtp N` caps the drafted tokens per step (default: the
    draft's block size minus one). The draft must be made for this target: its embedding width, its target
    layers and its tensor shapes are checked at load, and a file that does not fit is refused. When the target
    GGUF has its own MTP head, the DFlash draft is used instead of that head.
  - an ordinary smaller model with the same vocabulary as the target (default `--mtp 4`).

  `PATH` is a `.gguf` file, a Hugging Face `.safetensors` file with its `config.json` next to it, or a
  directory holding either. Safetensors DFlash checkpoints are converted once and written next to the source as
  `model-dflash-q4_0.gguf` (`STRATA_DFLASH_Q8=1` writes and reads `model-dflash-q8_0.gguf`;
  `STRATA_DFLASH_RECONVERT=1` converts again). `STRATA_DFLASH_BLOCK=N` fixes the block size instead of adapting
  it to how many drafts are accepted.
- `--spec-type LIST` drafts from text that is already in the context, with no draft model: a comma-separated
  list of `suffix`, `ngram-simple`, `ngram-map-k`, `ngram-map-k4v`, `ngram-mod`, `ngram-cache`. It pays on
  output that repeats the prompt (code edits, quoting, structured data). It combines with `--mtp`,
  `--mtp-model` and `--draft-model`: the lookup drafts when it finds a match (next to a DFlash draft, only on a
  long match) and the model drafts otherwise.
- Inkling 2 drafts with `--draft-model PATH` (a DSpark draft file) and with `--spec-type`; it has no MTP head, so
  `--mtp` and `--mtp-model` are ignored with a warning. Drafts need the GPU path, and one pass checks at most 16
  rows. In a layer whose experts are not all in VRAM the rows of a check share few experts, so on a card that does
  not hold the whole model a draft model gains little. RTX 3060 12 GB, `Inkling-2-Mini-IQ4_NL.gguf` (17.6 GB, 15
  of 24 expert layers in VRAM on CUDA, 16 on Vulkan), `bench --pp 512 --tg 128`, two runs of each: CUDA 31.1 and
  35.2 tok/s without drafts, 48.5 and 52.4 with `--spec-type ngram-simple` (the bench text repeats, so nearly
  every draft is accepted), 35.1 and 35.6 with the DSpark file (285 of 294 drafts accepted); Vulkan 22.8 and 27.0
  without drafts, 51.1 and 56.2 with the lookup, 29.2 and 30.4 with the DSpark file. The batched check rounds
  differently from one-token decoding, so greedy output can differ at a near tie.
- `--chunk`, `--threads` prefill chunk size and CPU expert threads. On Linux, GPU and `--fast-cpu` runs default to the physical
  core count when no explicit or calibrated thread count is available (SMT siblings only add contention; on the 6-core/12-thread reference machine 6 beats 12 by ~20%).
  Without `--chunk`, a GPU load that runs VRAM out with the default (4096) or calibrated chunk halves it down to
  512 and loads again, saying which chunk it took; a `--chunk` given on the command line is kept and fails as before.
  `rustingstrata calibrate` measures the best chunk, draft count and short-prompt threshold and later runs read them
  from `~/.cache/rusting_strata/strata-<model>[-backend][-dev…].json` unless flags override. The suffix uses the
  backend that actually opened (so a CUDA to Vulkan fallback writes the Vulkan file). The models with their own
  forward are calibrated too; see [CALIBRATION.md](CALIBRATION.md) for the budgeted search and the `calibrate spec`
  sweep.
  `XDG_CACHE_HOME` moves that folder to `$XDG_CACHE_HOME/rusting_strata` (on Windows it is
  `%LOCALAPPDATA%\rusting_strata`). In a container, set it to a mounted path: `docker run --rm` otherwise discards
  the file on exit, and the next container runs uncalibrated. The file names the GPU it was measured on, and a file
  measured on another GPU is ignored with a warning. It also holds the size of the GGUF file: another file with the
  same name (from another repo or quantizer) does not use it, and a warning asks to calibrate again. Vulkan adds
  `-vulkan` to the name, and a run on several cards adds the devices in `--device` order (`-dev0-1`), so a two-card
  calibration does not replace the one-card one.
  A load prints the values it uses and where each came from: `settings: ctx 32768, kv q8, chunk 2048
  (calibration), mtp 1 (preset), short 32 (default), threads 6 (default), cache-ram 4096 MB`.
- `--preset FILE` (any command) reads flags from a file, one `name = value` line each, with the flag names
  (`-` or `_`), so the settings of a setup live in one file:

  ```toml
  # qwen-32k.toml
  model = "/models/Qwen3.6-35B-A3B-UD-Q2_K_XL.gguf"
  ctx = 32768
  kv = "q8"
  fixed_experts = true
  device = [0, 1]
  ```

  `rustingstrata serve --preset qwen-32k.toml` runs it, and a flag on the command line wins over the file
  (`--ctx 8192`). A key that only another command takes is skipped (one file serves `serve`, `chat` and
  `calibrate`); a key that is no flag at all is an error. A flag can be set to `true` but not turned off from the
  file. `rustingstrata calibrate --preset qwen-32k.toml` measures that setup and writes the tuned `chunk`, `mtp`
  and `short` into the file (a line it had is replaced in place, comments stay), where later runs read them as
  flags; the calibration file is written as before for runs without a preset.
- `STRATA_AVX512=1` uses the AVX-512 kernels for experts that run on the CPU, in a build for a CPU that has
  AVX-512 VNNI and VBMI (a `target-cpu=native` build on such a machine; the release binaries do not have them). Their
  results differ from the default kernels in the last bits, so greedy output can change at a near tie.
- On a CPU with AVX-512 VNNI and BMI2 (checked at run time, so the release binaries use them too), IQ2_XXS, IQ2_XS
  and IQ3_XXS experts on the CPU use AVX-512 kernels: two sub-blocks a step, the signs as a byte mask instead of a
  table load per 8 weights. They give the bits of the AVX2 kernels and run 1.3-1.5x faster on one thread; prompts
  that run experts on the CPU (`--prefill-cpu`, batch steps) read each weight row once for eight tokens in these
  three and in IQ2_S, IQ3_S, Q2_0 and IQ4_NL; sixteen at a time where a prompt routes that many tokens to one expert,
  the grid types then with the signs in the weights and 128 added to the activations (one instruction fewer a token,
  same bits). For leftover tails, single-token tails use a single dot, 2-9 tokens use
  eight-token calls (plus a single dot for 9), and 10-15 tokens use a padded sixteen-token call (bit-identical to
  individual dots).
- A decode step's CPU experts run in one dispatch a layer: the threads take gate/up rows from one counter, and the
  thread that finishes an expert's gate/up opens its down rows, so workers can claim ready down-projection chunks from
  any finished expert instead of waiting in expert order or at a barrier between passes (keeping the same accumulation
  order and bits). Decode reuses the worker's scratch buffers across MoE layers. The CPU expert time a token went
  down 13-15% on Qwen3.8-Flash-Next IQ3_XXS (16 threads). Set `--no-fused` to use the two-pass CPU path for decode
  and prefill.
- `--pin` pins the CPU expert pool to one logical CPU on each physical core but the first (one thread a core,
  so one fewer than the cores), and the thread that drives the GPU to the first core and its SMT sibling. With
  `--arena` it was the fastest decode measured on Qwen3.8-Flash-Next IQ3_XXS (see
  [BENCHMARKS.md](BENCHMARKS.md#qwen38-flash-next-gsq-rco-iq3_xxs-vs-strata)); off by default, measured on one
  machine only.
- `--arena` reads eligible model shards into anonymous memory at load instead of mapping it (64 MB pieces on one
  thread a CPU, ~7-11 s for 45 GB from the page cache), if it fits with 6 GB of RAM to spare, and pins it for the GPU.
  The CPU experts then read anonymous memory (about 3% less CPU expert time a token in the Qwen3.8-Flash-Next
  measurement in [BENCHMARKS.md](BENCHMARKS.md#qwen38-flash-next-gsq-rco-iq3_xxs-vs-strata)). The
  copy takes the RAM of the file and drops the file from the page cache as it goes, so a later run of a mapped model
  reads it from the drive again (`cat` the file to `/dev/null` first). Prompt staging copies from it with one DMA each,
  skips `madvise` read-ahead for arena-backed weights, and can begin staging the next layer's likely cold experts before
  the current layer's combine finishes.
- `--host-share N` (needs `--arena`, CUDA):
  in a layer where a token misses at least N experts in VRAM, the GPU computes the last of them from the pinned host
  copy over PCIe, beside the CPU's. Off by default (0): with the pinned CPU pool it was slower in every measurement.
- `--prefill-cpu`: prompt chunks run a share of the experts that missed VRAM on the CPU, beside the staging
  copies. The split adapts to measured CPU and GPU completion times (using CUDA events where available) and weighs each
  expert by both transfer savings and routed row count. On CUDA, pinned activation downloads overlap routing and CPU
  expert outputs are packed into one contiguous upload on the copy stream while GPU work finishes. `--cpu-frac`
  fixes the share to a value from 0 to 1 when CPU prefill is active. Prompt output can differ slightly from the GPU-only path. With
  `--arena` and `--pin` on Qwen3.8-Flash-Next IQ3_XXS, prompt speed reached ~646 tok/s (up from
  ~450-470 tok/s earlier; see [BENCHMARKS.md](BENCHMARKS.md#qwen38-flash-next-gsq-rco-iq3_xxs-vs-strata)).
- A sufficiently long prompt chunk (tokens x experts used >= 4 x experts) stages some experts outside VRAM at the
  start of each layer so the copies overlap attention or DeltaNet; when the next layer's weights are pinned
  (`--arena`), prefill also starts staging the next layer's likely cold experts before the current combine.
  The window adapts to how many of the early copies the GPU uses and leaves room for the planned CPU share.
  The staging area holds three groups of 16 experts. Without the arena the copies stage through host memory first.
- `STRATA_TQ_F32=1` runs the CPU experts of trellis files (Gyro TQ2_T, TQK6, TQK7) with the f32 kernel. By default
  they use an int16 codebook against int8 activations, as the original Strata does. On a Ryzen 5 7600X with the
  RTX 3060 at `--vram-margin 4096` (about 8 GB free) and `--fixed-experts`, Gyro-S decodes at 12.3-12.6 tok/s with the
  integer kernel against 8.3-8.7 with the f32 one. The two do not give the same bits, so greedy output differs.
- `--vram-margin` MB of VRAM left free. One value applies to every device; `512,256` gives one per device in
  `--device` order, and `0:512,1:256` gives one per GPU index. On a GPU that drives no display, `--vram-margin 256` keeps more experts
  resident (+1-2% prefill); 128 runs out of memory.
- `--tail-skip R` (off by default) trades answer quality for decode speed on a card that holds few experts: an expert
  outside VRAM that a token ranks at R or lower among its picks (0-based, by routed weight) is neither read nor
  computed, and its weight is dropped without rescaling the others. In a verify window (MTP or other drafts) an
  expert is skipped only when every token that picked it ranks it that low. Experts in VRAM and prompt processing are
  unchanged; the answers differ from the model's, so greedy output changes. With Qwen3.6's 8 picks a token,
  `--tail-skip 6` drops at most the last two. On a GTX 1660 SUPER with 1.7 GB of Qwen3.6-35B-A3B's experts in VRAM, 6
  decodes 6% faster than off and 4 decodes 10% faster, and the most likely next token changes at 5% and 7% of
  positions; with 3 GB in VRAM the gain is 2% and 5%. The expert hit rate still counts skipped experts as misses, and
  the run ends with a `tail skip: N of M CPU expert picks dropped` line. Main engine and Inkling 2; not with
  `--parallel`, and on Inkling 2 not with `--fixed-experts`, which turns off the expert pool it works on. The idea is
  PolyStrata's route tail skip.
- `--kv q8` halves the KV cache (345 instead of 650 MB at 32K) at about 6% slower 32K decode and 14% slower 32K prefill.
  `--kv q4` and `--kv q2` store it in 4-bit and 2-bit form (about 28% and 19% of the f16 size) for very long
  contexts. Attention then reads rounded keys and values, so the output can differ from f16; q2 differs most.
  The head size must be a multiple of 32, and `--llama-numerics` needs the f16 cache. `calibrate` takes the
  same `--kv` value as the runs that will use it.
- `--kv turbo4` (CUDA) uses TurboQuant: each 128-value K/V block is signed-Walsh rotated, quantized with
  4-bit Lloyd-Max centroids, and stored in about 28% of the f16 cache size. Q is rotated by the same transform
  when the K cache is TurboQuant, and the attention output is de-rotated when the V cache is TurboQuant.
  `--kv turbo4-3`, `turbo4-2`, `turbo3`, `turbo2` and `turbo3-2` select narrower K/V centroids.
- `--k TYPE` and `--v TYPE` set the two cache formats independently (CUDA). Either half may be `f16`, `q8`,
  `q4`, `q2`, `turbo4`, `turbo3` or `turbo2`; for example `--k f16 --v q4` or `--k turbo4 --v turbo3`.
  A mixed layout allocates each half with its own word width. The Vulkan backend only supports symmetric
  legacy formats. Text can differ from f16 because attention reads rounded keys and values.
- `calibrate --mtp-model PATH` or `--draft-model PATH` measures with that draft file loaded, so the chunk and the
  expert placement see the VRAM it takes, and picks the draft count. Runs with the same `--mtp-model` or
  `--draft-model` file use that count unless `--mtp` is given; runs with another draft file or none do not.
- `calibrate --model ~/models` calibrates every model in a folder (and its subfolders, as the chat page lists them),
  one after another, with the other flags applied to each. A model that fails is reported and the rest go on. All
  architectures are included: Inkling 2, Hy4, GLM, DeepSeek and Gemma 4 are measured through their own `bench` path.
  `--mtp-model` and `--draft-model` need a single model file.
- `--thinking-budget N` (`chat` and `serve`) ends the thinking block after `N` tokens by inserting `</think>`,
  so the model goes on to the answer (0, the default, is no limit). A request overrides it with
  `thinking_budget` or `chat_template_kwargs.thinking_budget` (Anthropic: `thinking.budget_tokens`).
- `--reasoning-effort LEVEL` (`serve`) is the `reasoning_effort` of a request that sends none: `none`, `off`,
  `minimal`, `low`, `medium`, `high`, `xhigh`, `max`, or a number from 0 to 0.99 (Inkling 2). Any other value stops
  the start. A request's own `reasoning_effort` wins; `none` turns thinking off as it does in a request. It acts on
  the models whose template reads an effort level (Qwen4 takes `xhigh`, `high` and `low`), as the request field does.
- `--short N` prompts shorter than `N` tokens skip the batched prefill and go token by token (default: from
  `rustingstrata calibrate`, else 32).
- `--allowed-hosts ai-server.lan` (or `STRATA_ALLOWED_HOSTS`) allows a LAN name when `serve` is bound to `0.0.0.0`.
- `--no-webui` (`serve`) serves only the API: `/` answers `404` instead of the chat page.
- `--cors-origin http://127.0.0.1:9999` (`serve`, comma-separated, or `*` for any origin) lets a web UI served from
  another origin call the server from a browser. The responses carry `Access-Control-Allow-Origin` (the request's
  origin when it is listed, or `*`), `Access-Control-Allow-Methods`, `Access-Control-Allow-Headers` (`Authorization`,
  `Content-Type`, `x-api-key` and what the preflight asks for) and `Vary: Origin`, and a preflight `OPTIONS` is
  answered `204` before the key check. Every other request still needs the key. Without the flag no CORS headers
  are sent and a browser on another origin cannot call the server. Set `--api-key` with it: without a key any page
  the browser opens may then use the server.
- `--auto-unload 600` (`serve`) frees the model after 600 seconds without a chat request: the VRAM and the memory of
  the process go back to the system, so an idle home server does not hold the GPU. The next chat request loads the
  model again with the same options and is answered after the load; the model stays in `/v1/models` meanwhile, and
  `/health` answers `200 {"status": "ok", "unloaded": true}`. Only chat requests count as use and load the model:
  the chat page, the model list, `/health` and the stats do not. The file stays in the page cache (`buff/cache`,
  which the system takes back when it needs the memory), so the load after an unload is faster than the first one.
  The saved conversation (prompt cache) goes with the model: the first request after a load prefills its whole
  prompt.
- `--alias prism` (`serve`) is the model name in `/v1/models` and in the replies, whatever file is loaded (default: the
  file name), so clients set up for `prism` keep working when another model is loaded. Calibration and the expert
  profile stay per file.
- Inkling 2, Hy4, GLM, DeepSeek, Kolibri and Gemma 4 run on their own code path. The server loads them like any other model
  (`serve --model <file>`, or from the chat page of a running server, in either direction), with these limits: one
  request at a time, greedy (`logit_bias` and `grammar` work; Inkling 2 also samples: `temperature`, `top_k`, `top_p`, `min_p`, `seed`; a seed repeats its
  text only with `STRATA_FIXED_EXPERTS=1`, because the adaptive expert split moves the logits a little),
  `/v1/chat/completions` only (no `/v1/messages`). `calibrate` measures their prefill chunk only
  ([CALIBRATION.md](CALIBRATION.md)). The context limit is `--ctx` (or the page's context setting) when given, else the trained context.
- `--ple FILE` (or `STRATA_PLE`) is for Qwen3.8 Flash-Next: the GGUF with the n-gram table
  (`per_layer_token_embd.weight`), for a model file without it (a `-noPLE` file) or to take the table from another
  file. Without `--ple`, a model file with no table takes the one `.gguf` next to it whose name has `PLE` in it and
  that holds the table; if there are none or several, the load stops and asks for `--ple`. It also names the shard
  of a split model that is not in the first shard's folder (unsloth's Qwen4 files keep the table alone in the last
  shard, so it can be on another drive). A `--ple`-named file used for a missing LAST shard may be a standalone
  n-gram GGUF with `split.no = 0` instead of the expected shard number, but it must hold
  `per_layer_token_embd.weight`; `--ple` names one file and is used at most once, and shards resolved from the
  model's folder must still match their number.
- `--lora PATH:SCALE` applies a LoRA adapter at runtime, see [LORA.md](LORA.md).
- `--mcp FILE` (`serve` only, or `STRATA_MCP`) lists the MCP servers whose tools the chat page may call, see
  [Tools (MCP)](#tools-mcp).

## Server API

`serve` speaks the OpenAI chat completions API (`POST /v1/chat/completions`, streamed or not, `GET /v1/models`).

- `GET /v1/models` lists the loaded model first, then every other model the chat page offers (the models folder, the
  Hugging Face and llama.cpp caches), each by its file name without `.gguf`. A chat request whose `model` is one of
  these names makes the server load that model in place of the loaded one, and is answered after the load; so a
  server started without `--model` serves whichever model the client picks. The replies in progress end first. A
  `model` that no listed file has is answered by the loaded model. If the load fails, the request gets `503` with
  the reason and the next chat request loads the model that was there before. With API keys only the admin key sees
  the other models and switches; a customer key sees and gets the loaded model.
- A streamed reply sends its response head when the model takes the request, before the prompt runs. While the prompt
  runs, and while the text of a tool call is held back, the stream sends the SSE comment `: keep-alive` every 15 s, so
  a client that stops after some minutes without a byte keeps reading. If the prompt fails after the head, the stream
  ends early.
  A model with its own forward (Inkling 2, Kolibri, Gemma 4, DeepSeek, GLM, Hy4) answers one request at a time; a
  streamed chat that waits behind another gets its head after 10 s in the queue and then the same comment every 15 s,
  so a client with a time limit for the head (OpenCode) waits for its turn. A refusal after that head is one
  `data: {"error": ...}` line.
- It runs one request at a time; `--parallel N` (GPU) decodes up to N together (4 requests: 164 tok/s in total on the
  RTX 3060, 41 each; see [HOSTING.md](HOSTING.md)). From 8 requests decoding at once (16 for a model with experts;
  `STRATA_BATCH_MIN` sets the count), a model without MTP, LoRA, Hadamard rotation or hyper-connections (CUDA and
  Vulkan) runs them in one batched forward, and the prompts of requests that arrive together are prefilled together. For a MoE
  model each expert is read once for all requests of the step, and the CPU runs the experts that are not in VRAM.
  Slot state that does not fit in VRAM is kept in RAM, and `--parallel` is lowered to the slots that fit. For a model
  without experts each slot's KV cache starts at 512 tokens and doubles when a request needs more, up to `--ctx`, so
  short requests do not each hold a full context (Qwen3-4B Q4_K_M on the RTX 3060 at the default `--ctx 4096`: all 64
  slots fit and 64 clients get 1725 tok/s in total, against 12 slots and 528 tok/s before); a request whose cache
  cannot grow for lack of VRAM fails alone. That forward
  rounds differently from the single-request one, so greedy output under load can differ at near-ties from the same
  request run alone. An image request (`--mmproj`) takes a slot too: its prompt runs a token at a time between the
  other slots' steps, and its reply decodes beside the batched forward, one token a step. With `--gpu` the image encoder runs on the GPU too
  (`STRATA_VISION_CPU=1` keeps it on the CPU; see docs/VISION.md).
- A prompt longer than the context gets `400` with the message `prompt is too long: N tokens, the limit is M (the
  request exceeds the available context size; raise --ctx)`. Agents that compact a conversation when it overflows
  (Pi, and others that look for the Anthropic or llama.cpp server words) start their compaction on it.
- `GET /props` answers like llama-server's (`default_generation_settings.n_ctx`, `n_ctx_train`, `model_alias`,
  `total_slots`), for clients with a llama.cpp provider that read the context size there.
- `temperature`, `top_k`, `top_p`, `min_p` and `seed` are honored; decoding is greedy when they are left out.
  `min_p` (0 to 1, `--min-p`, default 0 = off) drops the tokens whose probability is below `min_p` times the
  best token's, as in llama.cpp.
- `logit_bias` is added to the logits before the token is picked, greedy or sampled, on every model (also the
  models with their own forward). Both forms work: the OpenAI object `{"15339": -100}` and llama.cpp's list
  `[[15339, -100], ["hello", 5], ["hello", false]]`. A text applies to each of its tokens. The bias is -100 to 100;
  -100 and `false` ban the token. A token id that is not in the vocabulary is a `400`.
- `grammar` (llama.cpp's GBNF, as a string) limits the reply to the text the grammar allows, for example
  `root ::= "yes" | "no"` or llama.cpp's `grammars/json.gbnf`. The reply ends only once the grammar is complete.
  Thinking is off for the request unless `chat_template_kwargs.enable_thinking` turns it on; then the model thinks
  freely and the grammar holds from `</think>` on, as in llama.cpp, so the answer is `content` and not reasoning. A grammar that does not parse is a `400` with the reason. With a grammar or a
  bias the GPU drafts (`--mtp`, `--spec-type`) are off for that request. When the grammar refuses the token the
  model picked, the whole vocabulary is checked against it (10 to 200 ms for a 150K vocabulary, more for grammars
  that let free text through). `/v1/messages` takes neither field.
- `response_format` (OpenAI) makes the reply JSON through the same grammar check: `{"type": "json_object"}` takes
  any JSON object, and `{"type": "json_schema", "json_schema": {"schema": {...}}}` (or llama.cpp's
  `{"type": "json_object", "schema": {...}}`) takes JSON that fits the schema. The schema may use `type` (one or a
  list), `properties` and `required` (the properties come in the schema's order, the ones that are not required may
  be left out), `items`, `enum`, `const`, `anyOf`/`oneOf`, `allOf` of one schema and local `$ref`s (`#/$defs/...`).
  Lengths, counts, `pattern`, `format` and number bounds are not checked. `{"type": "text"}` is the default.
  A request with both `grammar` and `response_format` is a `400`.
- `presence_penalty` and `frequency_penalty` (OpenAI, -2 to 2) and `dry_multiplier`, `dry_base`, `dry_allowed_length`
  (the DRY sampler, llama.cpp server names) act against repetition loops. They count only the tokens of the reply,
  not the prompt, and do not apply inside a tool call. `--presence-penalty`, `--frequency-penalty`,
  `--dry-multiplier`, `--dry-base` and `--dry-allowed-length` set the values for requests that leave them out. All
  are off by default, and they need a temperature above 0: greedy decoding does not use the sampler.
- `repeat_penalty` and `penalty_last_n` (llama.cpp server names; `--repeat-penalty`, `--penalty-last-n`) follow the
  same rules. A repeat penalty above 1 (1.1 is usual; 1 is off, the default) lowers every token among the last
  `penalty_last_n` tokens of the reply (default 64; 0 turns it off, -1 takes the whole reply). As in llama.cpp the
  same window holds for the presence and frequency penalties.
- `serve --force-sampling` ignores the sampling fields of requests (`temperature`, `top_k`, `top_p`, `min_p`, the
  penalties and DRY), so the server's flags hold for clients that send their own values and cannot be told not to.
- `max_tokens` (or `max_completion_tokens`) and `stop` (up to 16 strings) work as in the OpenAI API; `n` must be 1.
  Without `max_tokens` (and without `--max-tokens` on the server) a reply runs until the model stops or the context
  is full.
- A request whose last message has role `assistant` (and no tool calls) continues that message: the reply holds only
  the new text. The chat page's continue button uses this.
- Thinking is on by default (`--think false` turns it off). A request overrides it with `chat_template_kwargs.enable_thinking`
  (Anthropic: `thinking: {"type": "enabled"}` or `{"type": "disabled"}`), or turns it off with
  `reasoning_effort: "none"` (for every model; the other levels act only on models whose template has them).
  Inkling 2 has no setting without thinking: at effort 0 (`--think false`, `enable_thinking: false` or
  `reasoning_effort: "none"`) the model itself still writes a short thinking block, in llama.cpp too. So with thinking
  off the engine makes the reply start with the answer. A request that declares tools keeps the short thinking block,
  because the tool calls get worse without it. A `reasoning_effort` in the request has priority over `enable_thinking`.
  Qwen4 reads the level too (`xhigh`, `high`, `low`, `off`, and the OpenAI names as the nearest of them; see
  [MODELS.md](MODELS.md#qwen4-35b-a3b-ud-q5_k_m-395-gb)). Its thinking is off when either the level or
  `enable_thinking` says so.
- The reasoning comes apart from the answer: as `reasoning_content` on `/v1/chat/completions` (also in a reply that
  ends in tool calls), and as a `thinking` block before the `text` block on `/v1/messages`. Streamed, that block's
  pieces are `thinking_delta`s, and it stops after an empty `signature_delta` (a local model has no signature).
- `tools` and `tool_choice` work as in the OpenAI API: calls come back as `tool_calls` with `finish_reason:
  "tool_calls"`. `tool_choice: "required"` does not force a call. A streamed chat on `/v1/chat/completions` sends each
  call's name as soon as the model writes it, and for a model with `<function=..>` calls (Qwen3.5, Qwen3.6, Qwen3
  Coder) a string argument as it is written, so a client can show a long file write while it runs. Other call formats
  send a call's arguments when the call is complete. This is the main engine; the Messages API and the separate
  forwards (Inkling 2, DeepSeek, GLM and the others) still send calls at the end.
- Each reply carries `usage` and llama-server's `timings` block (`prompt_n`, `prompt_ms`, `prompt_per_second`,
  `predicted_n`, `predicted_ms`, `predicted_per_second`, `cache_n`), in the body or in the last chunk of a stream, on
  every model, so llama-swap shows the prefill and decode speed.
- The server adds each answered chat to `usage.json` next to the default models folder
  (`~/.local/share/rusting_strata/usage.json` on Linux). `rustingstrata stats` prints the totals over all runs, by model
  and by API key name (`open` without `--api-keys`): requests, prompt, cached and reply tokens, prefill and decode
  speed, and the first and last day. Delete the file to start again. `--usage-log` still writes one line per request.
- The prompt follows the model's own chat template, rendered like llama.cpp's `--jinja`.
- `POST /tokenize` and `POST /detokenize` work as in llama.cpp's server: `{"content": "text", "add_special": false,
  "with_pieces": false}` gives `{"tokens": [...]}` (with pieces each entry is `{"id", "piece"}`, and a piece that is
  not whole UTF-8 is its list of bytes), and `{"tokens": [...]}` gives `{"content": "text"}`. `add_special` puts the
  BOS token in front when the model asks for one.
- The inline status panel is opt-in with `--pretty`; timestamped status logs are the default. The panel uses stderr, so model text remains on stdout. Chat and `generate` show live prefill while streaming and print the completed decode rate after each response. `serve` shows prefill and decode live; `serve --parallel` reports aggregate rates and active request count. The idle server panel retains average/last-request rates and available draft/expert summaries. See [Terminal](#terminal) for the graph, width and refresh-interval options.

`POST /v1/messages` speaks the Anthropic Messages API (text, `tool_use` and `tool_result` blocks, streamed or not, the
key in `x-api-key`, and `POST /v1/messages/count_tokens`), so Claude Code can use the server:

```sh
ANTHROPIC_BASE_URL=http://127.0.0.1:8080 ANTHROPIC_API_KEY=secret ANTHROPIC_MODEL=local ANTHROPIC_SMALL_FAST_MODEL=local claude
```

OpenCode and other agents use the OpenAI address.

## Prompt caching

- When a request repeats the previous request's messages and adds new ones, only the new part is prefilled
  (`usage.prompt_tokens_details.cached_tokens`).
- Qwen3.6's template leaves the think block out of replies before the last user message, so each new user message would
  change the earlier turns and force a full prefill. RustingStrata keeps those blocks by default;
  `--preserve-thinking false` (or `chat_template_kwargs.preserve_thinking` in a request) follows the template.
- A request with another history (an agent's side request for a title or a summary) parks the conversation's state in
  host memory (`--cache-ram`, 4096 MB by default), and the next request that continues it takes it back.
- `--prompt-cache FILE` keeps the cached conversations over a restart: the last one and the parked ones (the newest
  4) are written to `FILE` after each request that prefills new history, and a server that starts with the same
  `FILE` continues them without a full prefill. The file holds the KV cache in the server's `--kv` type and is only
  read by the same model, `--kv` and device split, so give each model its own file. With `--cache-ram 0` it parks up
  to 2048 MB.
- With customer keys, each key reuses only its own cached conversations; see [HOSTING.md](HOSTING.md).
- `serve --slot-save-path DIR` turns on llama-server's slot endpoints (admin key only, main engine on the GPU):
  `POST /slots/0?action=save` with `{"filename": "a.bin"}` writes slot 0's cached prompt to `DIR/a.bin`
  (`n_saved`, `n_written`, `timings.save_ms`), `?action=restore` with the same body reads it back (`n_restored`,
  `n_read`, `timings.restore_ms`), and `?action=erase` drops it (`n_erased`). The next request whose prompt starts
  with the restored tokens prefills only the rest, even after a restart. The file holds the KV cache in the
  server's `--kv` type and is only read by the same model, `--kv` and device split. A file name is letters, digits,
  `-`, `_` and `.`, with no folder. Under `--parallel` the slot ids are 0 to N-1, and a slot that is answering a
  request is refused. Without the flag, and for the models outside the main engine, the endpoints answer 501.
- `POST /v1/vram` with `{"reserve_mib": N}` (admin key only, main engine) lends expert-cache VRAM to another program
  on the same GPU, or takes it back. The cache shrinks or grows until N MiB of the card are free, counting what every
  program holds, between one slot a pool and the size it loaded with; `null` (or `{}`) keeps the `--vram-margin` the
  model loaded with, which grows it back (to a few percent short of its loaded size). The experts that lose their
  slot run on the CPU, so answers go on, slower; growing back fills the slots with the experts routed most lately.
  With `--parallel` it runs between two decode steps, otherwise after the reply being written. It answers `status`,
  `reserve_mib`, `expert_slots`, `expert_slots_full`, `expert_cache_mib`, `expert_cache_full_mib`, `vram_free_mib`
  and a `devices` list (one entry per GPU of a split), or 400 with the reason; check `vram_free_mib` against the
  reserve, since the cache never goes below its floor. The old slots are freed before the new ones are taken, and an
  error after that leaves the cache unusable: load the model again. Models outside the main engine answer 501. The
  request follows PolyStrata's `POST /v1/vram`.

## Several GPUs

`--device 0,1` splits the layers over the cards in proportion to their free VRAM, so more experts stay resident. The
cards run one after the other, so one request gets more memory, not twice the speed of one card. MTP drafting is off on
a split model. The HIP backend runs one device, so `--device 0,1` is refused with `--backend hip`.

An index is the same card on both backends. NVIDIA cards are counted as CUDA counts them (by default the fastest card
first, which is not the order of `nvidia-smi`), on Vulkan too; the other Vulkan devices follow, dedicated cards before
integrated ones. The load prints the card of every index (`cuda device 1: ...` or `vulkan device 1: ...`).

The split by free VRAM does not know which card is faster or which sits on a slow PCIe link (x1 riser, x4 slot).
`--split 30,70` (or `STRATA_SPLIT=30,70`) sets the share of the layers per card by hand, in `--device` order; the load
prints each card's layers and its measured host-to-VRAM copy rate. `rustingstrata calibrate` does not measure or write
a split: it times the chunk, drafts and short-prompt threshold with the split the run will use, and `--split` is
accepted for symmetry but ignored with a note. To compare card orders, calibrate `--device 1,0` too: each order has
its own file (`strata-<model>-dev0-1.json`, `-dev1-0.json`), and a run uses the file of the order it is given.
AMD cards clock down in the gaps while the other card works; `echo high >
/sys/class/drm/cardN/device/power_dpm_force_performance_level` (as root, per card) took a two-card split from 44 to 57
tok/s in one report.

### Inkling 2 on several GPUs

Inkling 2 is the model this work targets, and `--device 0,1` is opt-in: the default is always one card, even on a
machine with two. With two cards the 24 expert layers are placed as whole slabs (the load line says how many and
where), a layer's FFN runs on the card that holds it, and the attention and tail stay on GPU 0.

`STRATA_DS_FAST_KERNELS` selects the kernels:

- `auto` (default): the tiled controllers, the 128-key decode attention (`ink_attn_128`, with `--kv q4`
  `ink_attn_128_q4`) and the 16-query prefill (`kp16`, f16 cache) only when the run has more than one device. One card
  keeps those fast kernels off. CUDA Q8 attention has its own switches below.
- `1`: force them on one card (the one-card kernel numbers in the PR).
- `0`: force the old kernels on two cards (the A/B).

Per-kernel overrides: `STRATA_CTRL_TILE=0` (per-token controllers), `STRATA_DS_ATTN_OLD=1` (scalar decode and
one-query-a-warp prefill), `STRATA_DS_ATTN_KP4=1` (four-query prefill).

Inkling 2 uses these settings:

| variable | default | effect |
|---|---|---|
| `STRATA_DS_FAST_KERNELS` | `auto` | enable the fast kernels listed above on multi-GPU runs |
| `STRATA_DS_PLAIN_FIRST` | unset; `chat`/`serve`/`bench` set `1` | keep the plain weights on GPU 0, where the decode state lives |
| `STRATA_DS_PF_TOKENS` | 2048 one card, 512 two | tokens of one prompt chunk (at most 2048) |
| `STRATA_DS_KV_TOKENS` | `--ctx` | KV rows GPU 0 must still be able to take before it gives up a slab |
| `STRATA_DS_PROF` | unset | print `inkling2: preloaded N/24 ...` and the per-chunk profile |
| `STRATA_DS_NO_AFFINITY` | unset | pick the GPU per expert instead of per stacked tensor |
| `STRATA_DS_NO_SEG_GRAPH` | unset | do not capture the segmented decode graph |
| `STRATA_CTRL_TILE` | follows `FAST_KERNELS` | `0` forces the per-token controllers |
| `STRATA_DS_ATTN_OLD` | off | `1` keeps the scalar decode and one-query-a-warp prefill |
| `STRATA_DS_ATTN_KP4` | off | `1` selects the four-query 128-key prefill for the A/B |
| `STRATA_DS_ATTN_Q8_SHARED` | on | CUDA full-attention prefill reuses each Q8 K/V tile across 1–4 query heads per KV head when the head dimension is 128. Set `0` to disable. |
| `STRATA_DS_ATTN_Q8_HD128` | on | CUDA single-token decode uses the specialized kernel for Q8 keys and values with head dimension 128, including CUDA graph replay. Set `0` to disable. |

Both Q8 settings apply on one or more GPUs. `STRATA_DS_ATTN_OLD=1` takes precedence.

`STRATA_INKLING2_MODEL` (path to the GGUF) only selects the model for `tests/inkling2_forward.rs`.

## Page cache

Experts that do not fit in VRAM are read from the GGUF through the page cache. A file system that keeps file data out
of the page cache (ZFS with `primarycache=metadata`) makes every run read them from disk again; load the model from a
file system that caches data, or from a tmpfs copy. On btrfs with `compress` (the CachyOS default) every expert page
read again from the drive is decompressed first: for a model larger than RAM that about doubled the CPU expert time
per token against XFS on the same drive model (issue #168). The load prints a note in that case; copy the model into a
folder marked `chattr +m` (no compression) or `chattr +C` (no copy-on-write, never compressed) before copying the
file in, or onto another file system.
`STRATA_HUGEPAGE=1` asks for huge pages on the model map. It made decode slower on a model larger than RAM (about 69-78
against 115 tok/s, many more major faults in the same report), so leave it off there.

When the model files fit in RAM with 4 GiB to spare, they are read into the page cache in the background from the
start and nothing is dropped, so experts that run on the CPU do not wait for the drive on their first use. A file that
holds only the Qwen3.8 Flash-Next n-gram table (`per_layer_token_embd`, 27 GB, a few rows read a token) does not count
toward that size: with it, a model whose weights fit was taken for one that does not, and the experts placed in VRAM
were dropped from the page cache (CPU expert time ~8% higher on IQ3_XXS). When the model fits, the CPU expert worker
also starts no read-ahead thread (and prefill skips its read-ahead thread once the model is preloaded or when weights
are in the pinned arena): its `madvise` calls then only took CPU time from the expert threads.
`STRATA_PRELOAD=1` forces that, `STRATA_PRELOAD=0` turns it off. On Linux the RAM is the cgroup's memory limit when
that is lower than the machine's RAM (a container or a systemd unit with `MemoryMax`), since the page cache counts
toward the limit. A limit set outside the container's own cgroup namespace is not visible: Docker inside an LXC
container sees no limit and the host's RAM, so give the Docker container its own `--memory` (or set
`STRATA_PRELOAD=0` and, on ZFS, `STRATA_DIRECT_ROWS=1`).
A model that does not fit is not read ahead, so its first prompt waits for the drive. `serve` runs one untimed
512-token prefill at load for that reason, for every model with routed experts (`warm-up: ... s` in the log;
`STRATA_WARMUP=0` skips it; see [MODELS.md](MODELS.md#gigachat-4-37b-a4b-q4_k_m-23-gb)). For
`Qwen3.8-Flash-Next-Gyro-S-TQ1_0` (58 GB) on the RTX 3060 / 30 GB RAM desktop, with the page cache emptied before
each start, the first 482-token request prefilled at 121 to 128 tok/s without it (3 runs, median 125) and at 132 to
203 tok/s with it (3 runs, median 202); the warm-up took 6.5 s.
A file on a network file system (SMB, NFS, a FUSE mount) is not read ahead, because that asks the server for the whole
file at once: its pages are read when they are used (`STRATA_PRELOAD=1` reads it ahead all the same).

On ZFS a page fault in a mapped file starts ZFS's own prefetch, which madvise does not reach. For the Qwen3.8
Flash-Next n-gram table, 16 scattered rows a token, that reads many times the bytes the rows need. So when the model
does not fit in RAM and the table is on ZFS, its rows are read with `O_DIRECT` instead of through the map;
`STRATA_DIRECT_ROWS=1` does that on any file system, `STRATA_DIRECT_ROWS=0` never.

Otherwise bytes copied to VRAM are dropped from the page cache (`MADV_DONTNEED`), so on a model close to the machine's
RAM the experts that missed VRAM keep their pages; `STRATA_COLD_KEEP=1` only marks them reclaimable instead. `serve` learns
the placement from the reply (16 swaps every 16 tokens after the prompt); `STRATA_ADAPT_EVERY` and
`STRATA_ADAPT_SWAPS` override that. A prompt moves at most 10% of the expert slots there and leaves the counts decode
learned, so each turn starts from the last reply's hot set (`STRATA_PREFILL_PROTECT=0` lets the prompt place freely);
`STRATA_RESET_COUNTS=1` turns that on for other commands.
