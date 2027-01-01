# Usage

Every command, flag and environment variable of `rustingstrata`. Install and quick start: [README](../README.md).
A server for other people: [HOSTING.md](HOSTING.md). Measured speeds: [BENCHMARKS.md](BENCHMARKS.md).

## Commands

| Command | What it does |
|---|---|
| (none) | Starts the server on http://127.0.0.1:8080 and opens the chat page. |
| `interface` | Asks for the model, the mode and the main settings, then runs the command they make. |
| `chat --model M` | Chat in the terminal. `-n` limits a reply (default 2048 tokens). |
| `generate --model M --prompt TEXT` | Generates `-n` tokens (default 32). `--prompt -` reads stdin. |
| `serve` | Chat page and API server. See [Server API](#server-api). |
| `bench --model M` | Speed test. The default prompt repeats a paragraph. With `--prompt-file FILE`, bench repeats or truncates the file’s token IDs to each requested length. Different inputs can route tokens to different MoE experts, so match the token IDs when comparing engines. One untimed prefill at the first prompt length warms up the model. Each measured run starts with a reset. Defaults: `--pp 512,4096`, `--tg 128`, `--reps 3`. |
| `calibrate --model M` | Measures the best settings for this machine. See [Calibration](#calibration). |
| `stats` | Prints what `serve` answered over all runs, by model and by API key name. |
| `update` | Replaces the binary with the newest release. `update --check` only checks. |
| `info`, `check`, `tokenize`, `perplexity`, `score` | Developer tools. Run them with `--help`. |

A failed command prints one `error: ...` line and exits with status 1. Colours go only to a terminal. `NO_COLOR=1`
turns them off.

`serve` adds each answered chat to `usage.json` next to the default models folder
(`~/.local/share/rusting_strata/usage.json` on Linux). Servers sharing that folder use `usage.json.lock` to take turns
updating the totals. To reset `stats`, stop the servers and delete only `usage.json`.

### Developer tools: `tokenize` and `score`

`tokenize` encodes text with the model's GGUF tokenizer and prints `{"tokens": [...]}`:

```bash
rustingstrata tokenize --model model.gguf --input "Hello, world!"
printf '<|im_start|>user\nhi<|im_end|>\n' | rustingstrata tokenize --model model.gguf --input - --parse-special
```

`score` teacher-forces `{"prompt": [ids], "continuation": [ids]}` (`--input -` reads stdin) and prints `{"argmax": [...], "top5": [[id, logprob], ...]}` for each continuation position.

With `--full-logits PATH`, `score` also streams the raw unnormalized logits incrementally to `PATH` (refusing to overwrite or truncate an existing file):

- **Format**: raw IEEE-754 `f32` little-endian (`<f4`), no header.
- **Dimensions**: `[n_positions, vocab]`, row-major, total size `n_positions * vocab * 4` bytes where `n_positions = continuation.len()`.
- **Position order**: `0..continuation.len()` — row `i` is the next-token distribution predicting `continuation[i]` (after `prompt` for `i = 0`, and after `prompt + continuation[..i]` for `i > 0`).
- **Vocabulary order**: `0..vocab`, matching the model's GGUF token IDs.

```bash
rustingstrata score --model model.gguf --input prompt.json --full-logits logits.bin
python3 -c 'import numpy as np; x = np.fromfile("logits.bin", dtype="<f4").reshape(n_pos, vocab)'
```

## Terminal

`rustingstrata interface` asks for the model, the mode (terminal chat, chat page, API server or speed test), GPU or CPU,
the context length and, for a server, the address. Enter takes the default in brackets. It prints the command it runs,
so you can copy it.

- Models: the last 10 picked here, the models folder, and the Hugging Face and llama.cpp caches. The last row takes a
  path to a file or a folder. `--models-dir DIR` lists another folder.
- GPUs: every NVIDIA card by default. For other cards type their numbers, such as 0,1.

| Flag | Default | What it does |
|---|---|---|
| `--pretty` | off | Status panel on stderr instead of the timestamped speed logs. Needs a terminal, not `TERM=dumb`. |
| `--graph` | off | Adds Braille graphs of prefill and decode speed. Requires `--pretty`. |
| `--status-interval T` | `500ms` with `--pretty`, else `2s` | `100ms` through `5s`. Or `STRATA_STATUS_INTERVAL`; the flag wins. |

`update` works on Linux and Windows x86_64. The old binary stays as `rustingstrata.old` until the next update. A
source build is replaced by the release build. A binary under `/usr/` or `/opt/` (the AUR package
`rustingstrata-bin`) or in winget's or Scoop's folders is left alone: use the package manager.

At start, `serve` and a double-clicked binary ask GitHub once, with a 5 s limit, and print one line if a newer release
is out. `STRATA_NO_UPDATE_CHECK=1` turns that off.

## Chat page

`rustingstrata` with no arguments opens the chat page. The page offers these models:

- The models folder: `%LOCALAPPDATA%\rusting_strata\models` on Windows, `~/.local/share/rusting_strata/models`
  elsewhere, or `serve --models-dir`.
- GGUF files in the Hugging Face cache (`~/.cache/huggingface/hub`, `HF_HUB_CACHE`, `HF_HOME`) and in llama.cpp's
  cache (`~/.cache/llama.cpp`, `LLAMA_CACHE`).
- Downloads from Hugging Face. Set `HF_TOKEN` for gated repos.
- A `.gguf` file by the full path the server sees. In a container that is a path inside the container.

Chats are kept on disk, one file per chat in `chats/` in the folder that holds `mcp.json` (see below). That works
when the page is opened on the same computer, or with the admin key. Otherwise the page keeps them in the browser.
The routes are `GET /api/chats` (`?q=` searches), `GET /api/chat?id=`, `POST /api/chat` and `POST /api/chat/delete`.

Empty sampler fields in the settings leave the server's flags in effect. `#selftest` after the address runs the page's
checks.

The models tab sets `--ctx`, `--kv`, `--cache-ram`, `--vram-margin`, `--mtp`, `--chunk`, `--parallel`, `--device`,
`--ple-rows` and `--auto-unload`. "Apply and reload" loads the model again with them. They stay until the server restarts. CPU threads
(`--threads`) set there give that load a thread pool of its own; 0 takes the server's back. For a GPU model with
no calibration file the page offers "calibrate".

The image projector (`--mmproj`) and the n-gram table (`--ple`) are set there too, by full path, and they belong to
the model that loads with them: another model keeps its own. Empty takes the default back (the flag, else a file next
to the model); `none` loads no projector.

A GGUF containing only the PLE n-gram table cannot run on its own. Select the matching model GGUF and enter the
table's path in the **n-gram table (PLE)** field. On the command line, use `--model model.gguf --ple table.gguf`.

`POST /api/load` does the same for a script, with the admin key only. It takes `"path"`, `"calibrate": true` and
`"options"`: `ctx`, `kv`, `cache_ram`, `vram_margin`, `mtp`, `chunk` (`"dynamic"` or a token count), `parallel`, `device` as a string such as
`"0,1"`, `auto_unload` in seconds (0 for never), `threads` (0 for the server's), `mmproj`, `ple`, `ple_rows` (`auto`,
`ram`, `disk`, or `""` for the `--router` section's or the server's own), `status_interval`, `pretty` and `graph`.

### Tools (MCP)

The chat page can call the tools of Model Context Protocol servers. List them in a JSON file, in the format other MCP
clients use. Pass it with `serve --mcp FILE` or `STRATA_MCP`. The default is `mcp.json` in the `rusting_strata` folder
that holds the default models folder.

```json
{"mcpServers": {
  "files": {"command": "npx", "args": ["-y", "@modelcontextprotocol/server-filesystem", "/home/me/notes"]},
  "docs":  {"url": "https://example.com/mcp", "headers": {"Authorization": "Bearer ..."}}
}}
```

- The `tools` switch beside `think` turns tools on. The tools tab in settings lists the servers and their tools, and
  says why a server did not start. Untick a server or a tool to keep it from the model.
- Each call waits for your answer unless "run tools without asking" is on. The tab also limits the tool rounds per
  reply and the length of a tool result.
- Tool definitions cost context and prefill time. The model needs a chat template with tool calls. The Qwen families
  have one.
- Only text results work. Resources, prompts, sampling and OAuth sign-in are not supported.
- `STRATA_MCP_TIMEOUT` (seconds, default 120) limits one answer from a server.
- On Windows a command starts through `cmd /c`. This path is not tested yet.
- API clients send their own `tools` and are not affected.

The routes are `GET /api/mcp`, `POST /api/mcp/reload` and `POST /api/mcp/call`. With keys set they need the admin
key. Without keys they answer only requests from the same computer that name it `localhost`, `127.0.0.1` or `[::1]`
and carry no proxy header (`Forwarded`, `X-Forwarded-*`, `X-Real-IP`). Behind a reverse proxy or a tunnel always set
`--api-key`: a proxy that adds no such header looks like a local browser.

### Chat appearance

Open **Settings → Appearance** or click the palette icon in the sidebar. Purple is the default for new browsers.
Choose purple, green, blue, dark, white or orange, or enable **Follow the model** to switch colors automatically.
You can also change the message text size, turn on the multicolor status bar, or hide the welcome illustration.
Turn off **Animate the welcome scene** to keep the planet still. If your device requests reduced motion,
the scene stays still automatically.
These preferences stay in your browser.

Use the model picker beside the message box to switch models. **Settings → Models** lets you download a model
or load a local GGUF.

### Chat attachments and workspace files

Use **Attach**, paste, or drop files into the chat to include them in your next message. UTF-8 text and code
(up to 256 KB each) count toward the model's context. Images need a vision model. A message accepts up to
12 attachments including up to four images, with a combined limit of 5 MB. You can remove attachments before sending.

Open **Files** to create, upload, filter, edit or download workspace files before the first message. This works
without Docker. Drop files into the panel to store them on the server (32 MB each). To share a supported file
with the model, open it and choose **Attach**. Tools can also read workspace files when enabled.
Workspace access follows the same key and local access rules as the MCP routes above.

### Run commands

The model can run shell commands and keep files for each chat. Each command runs in a new Docker container, so Docker
must be installed and running. The settings show a "set up" button that builds the image (a few hundred MB, once).

- The container has no network, a read-only system, no extra rights, and limits on CPU (1), memory (512 MB),
  processes and time (20 s by default, at most 60 s). Output past 64 KB is cut.
- It runs as your user. Its only writable folder is `/workspace`, which is `workspaces/<chat id>` in the folder that
  holds `mcp.json`. Files there stay until the chat is deleted. One file may be up to 32 MB.
- `STRATA_SANDBOX_NET=1` turns the network on. `STRATA_SANDBOX_IMAGE` names another image; "set up" then pulls it.
- Do not give a command anything secret: the model sees its output.

Projects group chats. A project's chats share its instructions, which go before each chat's own system prompt, and
one folder: `workspaces/<project id>`, kept until the project is deleted. A project can use a folder on this computer
instead. Commands then change the real files there, so pick a folder you can lose or have a copy of. Every `.git`
in it (submodules too) is read-only for commands, and a `.git` a command makes anywhere in it is removed after it. A command can still change
or add any file, including scripts you run later, so use a folder you can check with `git diff` before you run
anything in it. A command can also lay out files that git reads as a bare repository; `git config --global
safe.bareRepository explicit` makes git ignore those. The folder must exist. It cannot be the
disk root, your home folder or a folder that holds it, a hidden folder in home such as `~/.ssh`, a system folder such
as `/etc` or `/usr`, the folder that holds `mcp.json`, or a folder another project uses. It is never deleted by the
page: deleting the project leaves it as it is. The file list skips `.git`, `node_modules` and `target` and
shows at most 1000 files. Deleting a project keeps its chats, outside any project. Projects are kept in `projects/`
beside `chats/`. The routes are `GET /api/projects`, `POST /api/project` and `POST /api/project/delete`.

The routes are `GET /api/sandbox`, `POST /api/sandbox/setup`, `POST /api/sandbox/run`, `GET /api/sandbox/files`,
`GET /api/sandbox/file`, `POST /api/sandbox/file` and `POST /api/sandbox/delete`. They are guarded like the MCP routes:
with keys set they need the admin key, without keys they answer only this computer. Behind a reverse proxy or a tunnel
always set `--api-key`: a proxy that adds no such header looks like a local browser.

## Flags

Flags apply to `chat`, `generate`, `bench` and `serve` unless noted. A load prints the values it uses and where each
came from:

```
settings: ctx 32768, kv q8, chunk 2048 (calibration), mtp 1 (preset), short 32 (default), threads 6 (default), cache-ram 4096 MB, ctx-checkpoints 0 (step 8192)
```

### Model and device

| Flag | Default | What it does |
|---|---|---|
| `--gpu` | off | Runs on the GPU. Experts that do not fit in VRAM run on the CPU. |
| `--backend NAME` | `cuda` if it loads, else `vulkan` | `cuda`, `vulkan` or `hip` (AMD through ROCm, see [HIP.md](HIP.md)). |
| `--device LIST` | `0` | GPU index, or several. See [Several GPUs](#several-gpus). |
| `--fast-cpu` | off | Without `--gpu`: a faster CPU path, for a machine without a usable GPU. |
| `--threads N` | calibrated, else the cores | CPU threads for expert work. `--gpu` and `--fast-cpu` runs count physical cores (Linux, Windows and macOS), other runs logical ones. |
| `--audio PATH` | off | Attach a mono 16 kHz PCM16 WAV to `chat` or `generate` with [MiniCPM-o 5.5](MODELS.md#minicpm-o-55). For spoken output see [voice](MINICPM_VOICE.md). |
| `--mmproj PATH` | an `mmproj*.gguf` next to the model | Projector for image input. See [VISION.md](VISION.md). |
| `--lora PATH:SCALE` | none | LoRA adapter at run time. See [LORA.md](LORA.md). |
| `--ple FILE` | below | Qwen3.8 Flash-Next: the GGUF with the n-gram table. Or `STRATA_PLE`. |
| `--ple-rows MODE` | `auto` | Where the n-gram table's rows are read: `ram`, `disk` (uncached by default) or `auto`. See [Page cache](#page-cache). |
| `--preset FILE` | none | Reads flags from a file. See [Presets](#presets). |
| `--verbose` | off | Prints the developer lines: what the driver offers, memory details, worker counters. Add them to a bug report. |

- `--fast-cpu`: on an i5-8365U with UHD 620, Qwen3.5 2B IQ4_XS decodes 7.6 tok/s against 2.5 tok/s on Vulkan. Greedy
  text can differ from the CPU reference at a near tie.
- DeepSeek, GLM, Hy4, Inkling 2, Kolibri and Gemma 4 ignore `--fast-cpu`. Models with multiple PLE layers and
  SenseNova-Loop (`sensenova_loop`) prefill token by token.
- Q1_0, PQ2_0, Q8_1 and Q8_K files run only on the CPU, MXFP4 files on the CPU, CUDA, Vulkan and HIP. PTQ1_0 weights (Ternary Bonsai from PrismML) are copied
  at load: 34/28 of the file's size in RAM, 6.3 GB for the 27B.
- `--ple`: a model file with no table (`per_layer_token_embd.weight`, a `-noPLE` file) takes the one `.gguf` next to
  it whose name has `PLE` in it. With none or several, the load stops and asks for `--ple`. The flag also names the
  shard of a split model that is in another folder. With your own table in `--ple`, the shard that held the old
  table can be deleted: the load skips the one missing shard. See [MODELS.md](MODELS.md).

### Context and memory

| Flag | Default | What it does |
|---|---|---|
| `--ctx N` | 4096 | KV cache size in tokens. |
| `--vram-margin MB` | not set (512 for the expert slots) | VRAM left free. `512,256` is per device in `--device` order, `0:512,1:256` per GPU index. `/api/load`'s `vram_margin` takes the same three forms. |
| `--ram-margin MB`, `--max-ram MB` | 512, 0 | Host RAM left free, or an absolute cap. See [LORA.md](LORA.md). |
| `--cache-ram MB` | 4096 | Host memory for parked conversations. See [Prompt caching](#prompt-caching). |
| `--ctx-checkpoints N`, `--checkpoint-min-step N` | 8, 4096 | Saves the state every N tokens while a prompt is prefilled, at most `--ctx-checkpoints` per slot (GPU, models with recurrent layers), so a request that keeps only an earlier part of the prompt starts from there. See [Prompt caching](#prompt-caching). |
| `--arena` | off | Reads the model into RAM at load instead of mapping it, if it fits with 6 GB to spare. On a discrete Vulkan card the experts of a main-engine MoE that is not all in VRAM (Qwen4, Qwen3.6 and the like, not the [models outside it](#models-outside-the-main-engine)) then move to host memory the GPU copies from directly. That memory stays taken while the model is loaded; on RADV the GTT size limits it, half of the RAM by default (`ttm.pages_limit`), and experts without room stay where they were. NemoChonk on Vulkan and HIP: [the experts alone](MODELS.md#vulkan-execution). On HIP, main-engine MoE models [hold expert pages in the mapped file](HIP.md#experts-outside-vram). |
| `--tail-skip R` | 0 (off) | Skips low-ranked experts outside VRAM. Faster decode, other answers. |

- `--ctx`: for Inkling 2, Hy4, GLM, DeepSeek, Kolibri and Gemma 4 it limits prompt plus reply. Their default is the
  context the model was trained on.
  With `STRATA_G4_RESIDENT=1` (see [MODELS.md](MODELS.md#run-the-whole-model-on-the-card-experimental)) Gemma 4 also sizes the
  KV cache of its full-attention layers for this many positions (sliding-window layers keep a bounded ring of rows),
  and reserves 4096 without the flag.
- `--vram-margin`: without the flag the expert slots leave 512 MB free and nothing else changes. With it, the margin is
  target for later device allocations too. The shared guard checks allocations of at least 1 MiB. It warns once
  when a buffer dips into the margin and refuses it if less than half would remain. The driver reports free
  memory after other applications' allocations. On a laptop, check which GPU drives the desktop and leave room
  for other programs, scratch and KV growth even on an idle card. Gemma 4, Kolibri and Raon
  then also keep a reserve for their K/V cache and prompt scratch, and Inkling 2's pool leaves the margin on top of its
  K/V room, so a given margin loads fewer experts than the same run without the flag. `--vram-margin 256` keeps more
  experts in VRAM on a GPU that drives no display (+1-2% prefill). 128 runs out of memory. The floor is untested on CUDA.
- `--arena` drops the file from the page cache, except where it takes the experts alone. Before a later run that maps the model, `cat` the file to `/dev/null`.
- `--tail-skip R`: a token ranks its picked experts from 0 by routed weight. An expert outside VRAM at rank R or lower
  is not computed. With Qwen3.6's 8 picks a token, `--tail-skip 6` drops at most the last two.
- On a GTX 1660 SUPER with 1.7 GB of Qwen3.6-35B-A3B's experts in VRAM, `--tail-skip 6` decodes 6% faster and changes
  the most likely next token at 5% of positions. The run ends with a `tail skip: N of M CPU expert picks dropped` line.
- `--tail-skip` works on the main engine and Inkling 2, not with `--parallel`, and on Inkling 2 not with
  `--fixed-experts`. The idea is PolyStrata's route tail skip.

### K/V cache

| Flag | Default | What it does |
|---|---|---|
| `--kv TYPE` | CPU: `f32`; GPU: `f16` | CPU: `f16` or `f32`. GPU: `f16`, `q8`, `q5`, `q4`, `q2`, `turbo4`, `turbo4-3`, `turbo4-2`, `turbo3`, `turbo2` or `turbo3-2`. |
| `--k TYPE`, `--v TYPE` | from `--kv` | CUDA/Vulkan: one half alone, such as `--k f16 --v q4`. No `turbo4-3`, `turbo4-2`, `turbo3-2`. CPU accepts only matching `f16` or `f32`. |
| `--kv-stream` | off | Pages the KV cache between host RAM and a VRAM-resident pool, so a context far larger than VRAM runs. See [KV_STREAM.md](KV_STREAM.md). |
| `--kv-resident-mib N` | `0` (auto-size) | VRAM MiB the paged pool keeps resident for prefill. A nonzero value also turns `--kv-stream` on. |
| `--kv-resident-mib-decode N` | `0` (auto-size) | VRAM MiB kept resident for decode. The pool grows to the larger of the two budgets; prefill keeps the smaller active cap. |
| `--kv-stream-mtp` | off | Pages the MTP draft head's KV into the pool too (it keeps its contiguous cache by default — faster at 450K+ context). Also turns `--kv-stream` on. See [KV_STREAM.md](KV_STREAM.md). |


- On CPU, the default `--kv f32` preserves the legacy F32 history. Explicit `--kv f16` allocates 16-bit
  `half::f16` K/V storage with F32 accumulation and can cause normal rounding differences. GPU-only quantized or
  mixed modes are rejected on CPU, and `f32` is rejected on GPU.
- On CPU, sliding-window attention layers use ring-buffer storage capped at the configured window;
  full-attention layers and models using QSA retain their full history.

- `q8` halves the KV cache (345 instead of 650 MB at 32K). 32K decode is about 6% slower, 32K prefill 14%.
- `q4` and `q2` take about 28% and 19% of the f16 size, for very long contexts. q2 differs most from f16.
- `turbo4` (TurboQuant) takes about 28% of the f16 size (72 B per 128 values). `turbo3` packs in 3 bits,
  50 B per 128 values; the other turbo types are narrower. A composite name (`turbo4-3`, `turbo3-2`) pairs a K and a V
  half, and a `turbo3` half is 3-bit like `turbo3`, not 4-bit.
- Every type but `f16` rounds keys and values, so the output can differ.
- The head size must be a multiple of 32. `--llama-numerics` needs the f16 cache.
- Vulkan takes `f16`, `q8`, `q4`, `q2` and `turbo*` (including split `--k` / `--v`).
- Give `calibrate` the `--kv`, `--k` and `--v` of the runs that will use the result.
- A model with experts keeps `--ctx` of K/V for its one slot: the expert slots take the VRAM a cache that started
  small would grow into. `STRATA_KV_GROW_MOE=1` starts it at 512 positions and doubles it when needed, and the expert
  slots get the difference. Qwen3.8-Flash-Next (q8, `--vram-margin 3000`, one slot) then decodes 37.7/35.2/44.7
  instead of 35.8/33.7/42.3 tok/s at 8K/32K/64K, with 144 to 1300 more experts resident.
- `STRATA_KV_WINDOW=1`: a cache that cannot grow for lack of VRAM keeps the last `cap - chunk - 128` positions
  (rounded up to 128) as a sliding window and drops the older rows, instead of failing with "no VRAM to grow a slot's
  KV cache". A line says where the window starts. Greedy output equals a full cache attending through the same window.
  The window drops BOS and the system prompt once it passes them, so it is off by default. With `--mtp`, and for a QSA
  model on Vulkan, the error stays.

#### KV cache in host RAM

`STRATA_KV_HOST=all` keeps the KV cache of every attention layer in host RAM instead of VRAM, and the VRAM it frees
holds expert slots. `STRATA_KV_HOST=N` moves the layers from block N on, counted from 0 (`0` is the same as `all`).
Any other value, such as `ALL`, a negative number or a block past the last, moves nothing. The `--kv-host all` and
`--kv-host N` flags override this variable for the current model. CUDA and HIP pin the memory and map it into the device address space.
On CUDA, `--llama-numerics` runs decode attention on the GPU over the mapped cache to preserve the reduction order.
Vulkan allocates the cache in host-visible memory instead (GTT
on a discrete AMD card), which the GPU reads over PCIe; there is no CPU decode attention on Vulkan, so every layer
decodes on the GPU over the host-backed cache — sparse layers reading only the rows they attend to, dense layers
the whole cache each token.

- The cache is pinned memory that the GPU maps, so the page cache cannot reclaim it: 1.4 GB for 262K tokens of `q4`
  on Qwen3.6-35B-A3B and on Qwen4-35B-A3B, 144 MB of it per attention layer. Every `--parallel` slot pins its own
  whole `--ctx` (4 slots: 5.6 GB), even on a model without routed experts, whose cache in VRAM grows with the request
  instead. The load does not check the RAM: size `--ctx` and `--parallel` to fit.
- On CUDA it asks for 2 MB huge pages and takes 4 KB pages when there are none; those cost the CPU attention about
  30% in TLB misses. On HIP the cache is `hipHostMalloc` memory: a layer the CPU decodes (dense, no sinks or
  window) is allocated coherent, while a layer only the GPU reads (sparse) is allocated non-coherent — the GPU may
  cache those pages, which makes its scattered reads ~2.5-3x cheaper, and the allocation no longer requires the
  device address to equal the host address. If the allocation fails, the load stops with the `cuMemHostRegister`
  (CUDA) or `hipHostMalloc` (HIP) error. On Vulkan the allocation is a host-visible buffer; a device with no such
  memory type fails the load.
- On CUDA and HIP a dense attention layer decodes on the CPU, on every logical core (`STRATA_HA_THREADS` sets the
  count), and reads its whole cache each token, so it slows down as the context grows. That needs `--kv f16`, `q8`
  or `q4`; with `q2`, a turbo type or different `--k` and `--v` types the GPU reads the cache over PCIe instead. On
  Vulkan every layer takes that GPU-over-PCIe path.
- A layer with sparse attention (Qwen4's) or a sliding window decodes on the GPU, which reads only the rows it attends
  to over PCIe, so a long context costs it little. A layer with attention sinks also decodes on the GPU, but reads its
  whole cache over PCIe.
- The MTP head's layer (`n_layer`) keeps its K/V in VRAM whatever `N` is, and its draft and verify rows decode on the
  GPU: a host-backed head would read its whole cache on the CPU every draft step, which at a long context costs more
  than the VRAM it frees.
- Prefill copies a layer's cache into a VRAM pair the size of one layer's K and V caches and runs the usual kernel on
  it. Without VRAM for the pair the load says so and prefill reads the cache over PCIe, as with `STRATA_HA_NO_STAGE=1`.

GTX 1660 SUPER (6 GB) at a 1300 MHz clock lock, Ryzen 7 5700X with 32 GB of DDR4-3000, one slot, `--ctx 262144 --kv
q4`, `STRATA_HA_THREADS` unset (16 threads). Decode after a short prompt and after a 28K-token one, and the prefill of
that prompt, in tok/s:

| Model | Setting | Experts in VRAM | Decode | Decode at 28K | Prefill |
|---|---|---|---|---|---|
| Qwen4-35B-A3B UD-IQ2_XXS | cache in VRAM | 333 | 37.6 | 34.3 | 315 |
| | `STRATA_KV_HOST=all` | 1825 | 42.7 | 38.1 | 321 |
| | `STRATA_KV_HOST=all --chunk 2048` | 2453 | 44.3 | 40.0 | 311 |
| Qwen3.6-35B-A3B UD-Q2_K_XL | cache in VRAM | 1693 | 53.1 | 39.8 | 373 |
| | `STRATA_KV_HOST=all` | 3019 | 48.6 | 17.9 | 372 |

The third row also sets `--chunk 2048`, which halves Qwen4's prefill buffers (1141 to 611 MB): that VRAM holds the
extra experts. Qwen4's sparse attention gains at every depth. Qwen3.6's dense attention loses 8% after a short prompt
and 55% at 28K: its CPU attention reads all 28K rows of each of its 10 attention layers every token.

#### Paged KV streaming

`--kv-stream`, or a nonzero `--kv-resident-mib` / `--kv-resident-mib-decode`, moves the full-attention
layers' KV cache into a VRAM-resident pool backed by pinned host RAM: 256-token pages move between the
two over the copy engine on a side queue that overlaps compute, and the two budgets size the pool for
prefill and for decode. f16/q8/q4/q2 caches, QSA models and `--mtp` compose; the turbo modes are not
paged yet, and a run that cannot use the pool says so and keeps the contiguous caches. Both model
families page: `gpu_model`'s dense/MoE layers and Inkling 2's full-attention layers (whose clip, decode and
prefill kernels exist on Vulkan, HIP and CUDA). On an RX 9070
XT (gfx1201), prefill beats the Vulkan backend at 64K and 128K contexts by +17–55% and +40–56%
respectively, and a long-running serve decodes 51% faster than the stock path. The mechanism, the
fallbacks, what is not paged and every measured number: [KV_STREAM.md](KV_STREAM.md).

### Sampling

At `temperature=0` the sampler picks the highest logit and ignores `seed`. A positive phase-specific temperature
can still enable sampling in that phase. Greedy output is best effort. Adaptive expert placement, batch size and
floating-point rounding can change close decisions. For repeatability on Qwen4, keep the same backend, weights
and prompt, use `--fixed-experts --llama-numerics --parallel 1 --mtp 0` and compare from the same cache state.

The defaults are the GGUF's own `general.sampling.*` values (llama.cpp's keys: `top_k`, `top_p`, `min_p`, `temp`,
`penalty_repeat`, `penalty_last_n`); a flag given on the command line overrides its key, and a request field
overrides both. Decoding is greedy when the GGUF sets no `general.sampling.temp` and no `--temp` is given (with
`STRATA_VERBOSE=1` a line says so), and with `--temp 0`. A bare `serve` on a model whose GGUF sets `temp` (Qwen4's sets
1.0, `top_k` 20 and `top_p` 0.95) samples at that temperature instead of greedily, and so skips the GPU's greedy decode
step. The models with their own decoder (`glm5-next`, `deepseek41`, `hy_v4_flash`, `kolibri1`,
`gigachat4`, `raon1`) stay greedy and ignore these settings; Inkling 2, NemoChonk Nano and Gemma 4 use them. The
penalties and DRY also need a temperature above 0. They count only the tokens of the reply, and not inside a tool
call.

| Flag | Default | What it does |
|---|---|---|
| `--temp T` | the GGUF's, else 0 | Sampling temperature; 0 is greedy. |
| `--top-k K` | the GGUF's, else 0 (all) | Samples only from the K most likely tokens. |
| `--top-p P` | the GGUF's, else 1 | Top-p. |
| `--min-p P` | the GGUF's, else 0 (off) | Drops tokens whose probability is below P times the best token's. 0 to 1. |
| `--seed N` | from the clock | Random seed. |
| `--presence-penalty X`, `--frequency-penalty X` | 0 | As in the OpenAI API, -2 to 2. |
| `--repeat-penalty X` | the GGUF's, else 1 (off) | Lowers every token among the last `--penalty-last-n` of the reply. 1.1 is usual. |
| `--penalty-last-n N` | the GGUF's, else 64 | Window of the three penalties. 0 turns them off, -1 takes the whole reply. |
| `--dry-multiplier X` | 0 (off) | The DRY sampler, against repetition loops. |
| `--dry-base X`, `--dry-allowed-length N` | 1.75, 2 | DRY base, and the repeat length that stays free. |
| `--force-sampling` | off | `serve`: ignores the sampling fields of requests. |

### Thinking

| Flag | Default | What it does |
|---|---|---|
| `--think`, `--think false` | on | Enables or disables thinking in `chat` and `serve`. SparkV1.1 also supports `generate --think`. |
| `--thinking-budget N` | 0 (no limit) | Ends thinking after N tokens by inserting `</think>` (`chat` and `serve`). |
| `--reasoning-effort LEVEL` | none | `serve`: the `reasoning_effort` of a request that sends none. |
| `--preserve-thinking false` | on | Follows the template. See [Prompt caching](#prompt-caching). |

`--reasoning-effort` takes `none`, `off`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`, or a number from 0 to
0.99 (Inkling 2). Any other value stops the start. `none` turns thinking off. The levels act only on models whose
template reads one. Qwen4 takes `xhigh`, `high` and `low`.

### Chat template

| Flag | Default | What it does |
|---|---|---|
| `--chat-template FILE` | the model's | Builds the prompt with a Jinja template file (`chat` and `serve`), like llama.cpp's `--chat-template-file`. |
| `--jinja` | off | Builds the prompt with the model's own template as written, instead of the built-in renderer. |

Use `--chat-template` for a finetune's or base model's template, or your own edits. Tool calls and thinking still
follow the model's own format, so a template that changes the tool-call format breaks tool calls. The template sees
what llama.cpp gives it: `messages`, `tools`, `add_generation_prompt`, `bos_token`, `eos_token`, `enable_thinking`,
`preserve_thinking` and `reasoning_effort`, plus `raise_exception` and `strftime_now` (UTC). An error in the template
stops the start with the file and line. In `serve`, an error the template raises for a request gives `400`. Both
flags work with the Qwen-family models only.

### Speed

| Flag | Default | What it does |
|---|---|---|
| `--chunk N`, `--chunk dynamic` | calibrated, else 4096; `dynamic` rests at `STRATA_CHUNK_MIN` (256) | Prefill chunk in tokens (GPU). `dynamic` lets each prompt take the buffer it needs out of the expert arena. |
| `--short N` | calibrated, else 32 | Prompts shorter than N tokens go token by token. |
| `--mtp [N]` | calibrated, else 0 | Drafts N tokens a step with the model's MTP head. |
| `--mtp-model PATH` | an MTP head next to the model | Takes the MTP head from a companion GGUF. Without the flag, a model with no head takes `mtp-<model file name>` from its folder, or the only MTP head there. |
| `--draft-model PATH` | none | Drafts with a separate model. Needs `--gpu`. Not with `--parallel`. |
| `--spec-type LIST` | `none` | Drafts from text already in the context, with no draft model. |
| `--spec-draft-n-max N` | 16 | `--spec-type`: most draft tokens checked per step. |
| `--spec-ngram-size-n N`, `--spec-ngram-size-m N`, `--spec-ngram-min-hits N` | 12, 48, 1 | `--spec-type`: key length, draft window, hits before drafting. |
| `--lookup-cache-static FILE`, `--lookup-cache-dynamic FILE` | none | `--spec-type`: lookup cache files. |
| `--prefill-cpu`, `--cpu-frac F` | off, adapts | Prompt chunks run a share of the experts outside VRAM on the CPU. `--cpu-frac` fixes the share, 0 to 1. Output can differ slightly. |
| `--pin` | off | Pins the CPU expert threads to physical cores. Measured on one machine only. |
| `--host-share N` | 0 (off) | Needs `--arena`, CUDA. It was slower in every measurement. |
| `--no-fused` | off | Uses the two-pass CPU expert path. |
| `--fixed-experts` | off | Never moves experts, for runs that repeat. Or `STRATA_FIXED_EXPERTS=1`. To repeat across restarts, fix the expert budget too: it follows the free VRAM at load. Set `STRATA_EXPERT_MB` (Qwen family) or `STRATA_DS_GPU_EXPERTS` (NemoChonk). |
| `--llama-numerics` | off | Matches llama.cpp's numerics for parity runs. Slower. |

- `--chunk`: without the flag, a GPU load that runs out of VRAM halves the chunk down to 512 and says so. With a fixed
  `--chunk N` the load fails. A model that cannot hold the arena loads a fixed 4096 instead (and halves that on the same
  retry); a `dynamic` load that still runs out of VRAM halves `STRATA_CHUNK_MAX` first, down to `STRATA_CHUNK_MIN`.
- `--chunk dynamic` uses GPU memory independently of `--arena`, which loads weights into system RAM.
  One GPU arena holds the expert pools from its start and the prompt's buffer at its top, so the VRAM a
  prompt does not use stays with the experts (6180 slots resident against 6060 with `--chunk 2048` on a 16 GB card). A
  prompt longer than the buffer hands the coldest experts to a host buffer, page-locked where the backend registers it
  for writes, and the pools take that VRAM back after it. The buffer costs up to a quarter of the RAM, and that cap is
  also how far the chunk grows (`STRATA_CHUNK_MIN`/`STRATA_CHUNK_MAX` bound it). With `--arena` on a discrete Vulkan card
  and all experts in the host memory it copies from, there is no such buffer: they come back from there (not with
  `--fixed-experts`). A fixed chunk reserves its scratch at
  the load and keeps no host copy. With `--vram-margin` set, the arena leaves the margin plus the scratch made after it
  free (QSA buffers, the int8 activation rows of the largest chunk), on every backend. A dense model, a LoRA, `--parallel` above 1, a multi-stream model,
  `STRATA_MAP_EXPERTS`, `STRATA_KV_GROW_MOE` other than `0`, and a load with no RAM for that host buffer keep a fixed
  4096-token chunk and say so, and an explicit `STRATA_EXPERT_MB` slot budget is not used (the arena sizes the pools).
- NemoChonk Nano takes `--chunk` too, with 1024 tokens as its default. With `STRATA_NEMO_FAST=1` on CUDA, Vulkan or HIP the default
  is 8192, halved down to 1024 where the VRAM is short, and `dynamic` takes the largest chunk that fits each prompt, up to
  `STRATA_CHUNK_MAX`. Elsewhere `dynamic` runs 1024 and says so. See [MODELS.md](MODELS.md#vulkan-fast-mode-prompts).
  If adding a second GPU moves recurrent layers to the CPU, check the device order. The GPU path needs all recurrent
  projections on the first device. Try the card with more free VRAM first and set `STRATA_DS_PLAIN_FIRST=1` to keep
  plain weights there while the budget and state reserve allow. Compare the same prompt with one card and look for
  CPU fallback warnings. A smaller `--ctx` or `--chunk` can also leave more space for state and scratch.
- `--mtp` needs a GGUF with an MTP head, such as the Qwen3.6-35B-A3B MTP files. [MODELS.md](MODELS.md) says which models
  have one and which need `--mtp-model`. Gemma 4 takes its drafter only from `--mtp-model`
  ([details](MODELS.md#draft-with-the-mtp-file)).
- Drafts pay most when the experts are in VRAM. With experts on the CPU it depends on the model and the card.
  Qwen4-35B-A3B UD-Q2_K_XL with 8 to 10% of its experts in VRAM (GTX 1660 SUPER, 1.8.8) decoded 15% faster with
  `--mtp 1` than without drafts, 7% faster with `--mtp 2` and 3% slower with `--mtp 3`. Qwen3.8-Flash-Next IQ2_XS on a
  12 GB card, with CPU experts on most tokens, decoded slower with `--mtp 1`.
- Drafts keep the sampling distribution. Greedy output can differ at a near tie. A request with a grammar or a logit
  bias runs without drafts.
- `--draft-model` takes a DFlash or DFlash2 draft made for this target, or a smaller model with the same vocabulary. It
  replaces the target's own MTP head. A DFlash file that does not fit the target is refused. `--mtp N` caps the drafts
  per step (default 4, or the block size minus one for DFlash).
  With partially offloaded experts, the default cap drops to three. Eight-token DFlash2 drafts with a selector
  try one draft after two blocks with no matches and restore the cap after two consecutive matches.
  `STRATA_DFLASH_BLOCK` fixes the block size and disables this adjustment.
- `PATH` is a `.gguf` file, a Hugging Face `.safetensors` file with its `config.json` next to it, or a directory holding
  either. A safetensors DFlash checkpoint is converted once, to `model-dflash-q4_0.gguf` next to the source.
- `--spec-type` takes a comma-separated list of `suffix`, `ngram-simple`, `ngram-map-k`, `ngram-map-k4v`, `ngram-mod`
  and `ngram-cache`. It pays on output that repeats the prompt: code edits, quoting, structured data.
  With `--mtp` on a model with DeltaNet layers, such as Qwen4, n-grams of up to 3 tokens take over once the head guessed
  8 tokens in a row right, until one is wrong.
- Inkling 2 drafts with `--draft-model` (a DSpark file) and `--spec-type`, on the GPU only. It ignores `--mtp` and
  `--mtp-model` with a warning.

### Server

| Flag | Default | What it does |
|---|---|---|
| `--model PATH` | none | The model to load. Without it the client or the chat page picks one. |
| `--router FILE` | none | Serves the models of FILE, one loaded at a time. See [Router file](#router-file). |
| `--default-model NAME` | none | With `--router`: the section loaded at startup. |
| `--addr ADDR` | `127.0.0.1:8080` | Address to listen on. |
| `--models-dir DIR` | the models folder | Folder of `.gguf` models the chat page offers. |
| `--api-key KEY` | none | The admin key: `Authorization: Bearer KEY` on every request. |
| `--parallel N` | 1 | Requests answered at once (GPU). See [Parallel requests](#parallel-requests). |
| `--max-tokens N` | what the context leaves | Most reply tokens a request may ask for, and the default. |
| `--max-body MIB` | 8 | Largest HTTP request body in MiB (saved chats and sandbox files keep at least 256 / 48 MiB). |
| `--auto-unload SECONDS` | never | Frees the model after this time without a chat request. |
| `--alias NAME` | the file name | Model name in `/v1/models` and in the replies. |
| `--no-webui` | off | Serves only the API. `/` answers `404`. |
| `--cors-origin LIST` | none | Origins whose pages may call the server from a browser, or `*`. |
| `--allowed-hosts LIST` | `STRATA_ALLOWED_HOSTS` | Allows a LAN name such as `ai-server.lan` when bound to `0.0.0.0`. |
| `--mcp FILE` | `STRATA_MCP` | See [Tools (MCP)](#tools-mcp). |
| `--slot-save-path DIR`, `--prompt-cache PATH` | none | See [Prompt caching](#prompt-caching). |
| `--api-keys FILE`, `--usage-log FILE` | none | Customer keys and the request log. See [HOSTING.md](HOSTING.md). |

- `--auto-unload 600` frees the VRAM and the process memory after 600 seconds. The next chat request loads the model
  again and prefills its whole prompt. Meanwhile the model stays in `/v1/models` with its last effective context
  limit. `/health` reports the same limit in `max_context` and answers `200` with `"unloaded": true`.
- `--cors-origin http://127.0.0.1:9999` answers a preflight `OPTIONS` with `204` before the key check. Set `--api-key`
  with it: without a key any page the browser opens may use the server.

### Presets

`--preset FILE` goes after the command. The file has one `name = value` line per flag, named with `-` or `_`.

```toml
# qwen-32k.toml
model = "/models/Qwen3.6-35B-A3B-UD-Q2_K_XL.gguf"
ctx = 32768
kv = "q8"
fixed_experts = true
device = [0, 1]
```

```bash
rustingstrata serve --preset qwen-32k.toml --ctx 8192   # a flag on the command line wins
rustingstrata calibrate --preset qwen-32k.toml          # writes the tuned chunk, mtp, short and threads into the file
```

- A key that only another command takes is skipped, so one file serves `serve`, `chat` and `calibrate`.
- A key that is no flag at all is an error. A flag can be set to `true` but not turned off from the file.
- `calibrate --preset` replaces the lines the file had and keeps the comments.

### Router file

`serve --router FILE` serves several models from one file, one loaded at a time. The file uses the preset syntax: the
`name = value` lines above the first section are flags for the server and every model, and each `[name]` section is one
model, named by its section header.

```toml
# router.toml
addr = "0.0.0.0:8080"
kv = "q8"

[small]
model = "Qwen3.6-35B-A3B-UD-Q2_K_XL.gguf"   # a path, relative to the router file's folder
ctx = 32768

[big]
model = "nokeepai/Qwen4-35B-A3B-Unbound-GGUF:Q6_K"   # a Hugging Face model
ctx = 262144
temp = 0.85
```

- A chat request whose `model` is a section name loads that model with its flags; the models folder is offered too. The
  router's models come first in `/v1/models`, under their aliases.
- `model` is a path relative to the router file's folder, or a Hugging Face `owner/repo/file.gguf` or `owner/repo:TAG`.
  A file that is not on disk is downloaded into the models folder at startup, before the server listens.
- Several sections can name the same file. For example, `[precise]` and `[creative]` can both set `model = "a.gguf"`
  with different `temp` values. Switching section names reloads the model with the chosen settings. Loading by path
  without a section name uses the first matching section in file order.
- A section's flags replace the shared ones for that model; flags on the command line win over both. A sampling flag
  (`temp`, `top_k`, ...) set in the file or on the command line also wins over the same field of a chat request, for
  the file's models.
- `--default-model NAME` loads a section at startup instead of loading none until a request names one; above the first
  section it is `default-model = NAME`. It also takes a model file, as `model` in a section.
- `--router` conflicts with `--model` and `--alias`, and goes without `--preset`: the file holds the flags itself.

### Calibration

```bash
rustingstrata calibrate --model model.gguf
rustingstrata calibrate --model ~/models     # every model in the folder and its subfolders
```

`calibrate` measures the best chunk, draft count, short-prompt threshold and CPU thread count. Later runs read them unless flags override.
The options and the file names are in [CALIBRATION.md](CALIBRATION.md).

The result goes to `~/.cache/rusting_strata`, to `$XDG_CACHE_HOME/rusting_strata` when that is set, or to
`%LOCALAPPDATA%\rusting_strata` on Windows. In a container, set `XDG_CACHE_HOME` to a mounted path: `docker run --rm`
otherwise discards the file on exit.

CUDA NVRTC cubins use that same directory by default. `STRATA_CUBIN_CACHE_DIR` moves **only** the cubins, when
several runs or a service need to share a writable cubin directory. It is not an alias for `XDG_CACHE_HOME`:
routing profiles, calibration results and the HIP paths stay where `XDG_CACHE_HOME` (or `%LOCALAPPDATA%`, or
`~/.cache`) puts them. An empty value is treated as unset. The cache key is unchanged: it hashes the generated
source, the target architecture and the NVRTC tag (toolkit version plus `STRATA_NVRTC_OPTS`); a cubin is reused
only for the same triple, and the NVRTC version/architecture guards still apply. Writes are published by
rename, so parallel processes cannot read a partial cubin.

## Server API

The chat page's **Stop** button closes the request. API clients can also disconnect during prefill.
The server checks between chunks and skips the rest of the prompt. Work already submitted to the GPU
can still finish. If you use a reverse proxy, it needs to forward client disconnects to the server.

```bash
curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" \
  -H "Authorization: Bearer secret" -d '{"messages": [{"role": "user", "content": "Hello"}], "stream": true}'

# Claude Code. OpenCode and other agents use the OpenAI address.
ANTHROPIC_BASE_URL=http://127.0.0.1:8080 ANTHROPIC_API_KEY=secret ANTHROPIC_MODEL=local \
  ANTHROPIC_SMALL_FAST_MODEL=local claude
```

| Route | What it does |
|---|---|
| `POST /v1/chat/completions` | OpenAI chat completions, streamed or not. |
| `GET /v1/models/{id}` | One model visible to this key, or 404. Percent-encode the ID in the path (`%20` for a space, `%25` for a literal percent sign). |
| `GET /v1/models` | The loaded model first, then every other model the chat page offers. |
| `POST /v1/messages` | Anthropic Messages API: text, `tool_use` and `tool_result` blocks, the key in `x-api-key`. |
| `POST /v1/messages/count_tokens` | Token count of a Messages request. |
| `GET /props` | As llama-server: `default_generation_settings.n_ctx`, `n_ctx_train`, `model_alias`, `total_slots`. |
| `POST /tokenize`, `POST /detokenize` | As llama-server. |
| `GET /slots` | Live GPU slots. During a request, `n_prompt_tokens` is the full prompt size and `n_prompt_tokens_processed` advances during prefill. Both reset to zero when idle. Customer keys see only their own slots. |
| `POST /slots/0?action=save` | Also `restore` and `erase`. See [Slot save and restore](#slot-save-and-restore). |
| `POST /v1/vram` | See [Lend VRAM](#lend-vram). |
| `POST /api/load` | See [Chat page](#chat-page). |
| `POST /api/unload` | Frees the model, as `--auto-unload` does. Also `/models/unload` as llama-server. See below. |
| `GET /health` | See [HOSTING.md](HOSTING.md). |

`POST /api/unload` needs the admin key. The body is empty, `{}`, or llama-server's `{"model": "name"}` (the name
is not checked: one model is loaded at a time). A server with a key also takes a form post. A server without keys
takes only JSON, so another web page cannot send it from the browser. Requests already running finish first. The
reply comes after the model is freed: `{"status":"ok","success":true,"unloaded":true,"model":"<name>"}`, with
`"model":null` when no model was loaded. The next chat request loads the model again, also without `--auto-unload`.

### Request fields

| Field | What it does |
|---|---|
| `model` | A name from `/v1/models`: the file name without `.gguf`. Another name than the loaded one switches the model. |
| `temperature`, `top_k`, `top_p`, `min_p`, `seed` | Sampling; overrides the flags and the GGUF's `general.sampling.*`. Left out, the flag's value applies, else the GGUF's. |
| `presence_penalty`, `frequency_penalty`, `repeat_penalty`, `penalty_last_n` | As the flags in [Sampling](#sampling). |
| `dry_multiplier`, `dry_base`, `dry_allowed_length` | The DRY sampler. |
| `max_tokens`, `max_completion_tokens` | Reply limit. Without it and `--max-tokens`, a reply runs until the model stops or the context is full. |
| `stop`, `n` | `stop` takes up to 16 strings. `n` must be 1. |
| `logit_bias` | -100 to 100, added to the logits. -100 and `false` ban the token. |
| `grammar` | llama.cpp's GBNF as a string, such as `root ::= "yes" \| "no"` or `grammars/json.gbnf`. |
| `response_format` | Makes the reply JSON. |
| `tools`, `tool_choice` | As in the OpenAI API. `tool_choice: "required"` does not force a call. |
| `chat_template_kwargs.enable_thinking` | Thinking on or off. Anthropic: `thinking: {"type": "enabled"}` or `{"type": "disabled"}`. |
| `reasoning_effort` | `"none"` turns thinking off on every model. It has priority over `enable_thinking`. |
| `thinking_budget`, `chat_template_kwargs.thinking_budget` | Overrides `--thinking-budget`. Anthropic: `thinking.budget_tokens`. |
| `chat_template_kwargs.preserve_thinking` | Overrides `--preserve-thinking`. |

- `model`: replies in progress end first, and the request is answered after the load. An unknown name is answered by
  the loaded model. A failed load gets `503` with the reason, and the next chat request loads the model that was there
  before. With API keys only the admin key sees the other models and switches.
- `logit_bias` takes the OpenAI object `{"15339": -100}` and llama.cpp's list
  `[[15339, -100], ["hello", 5], ["hello", false]]`. A text applies to each of its tokens. An unknown token id is a
  `400`.
- `grammar`: the reply ends only once the grammar is complete. Thinking is off unless `enable_thinking` turns it on.
  Then the grammar holds from `</think>` on. A grammar that does not parse is a `400` with the reason.
- `response_format`: `{"type": "json_object"}` takes any JSON object. `{"type": "json_schema", "json_schema":
  {"schema": {...}}}` or llama.cpp's `{"type": "json_object", "schema": {...}}` takes JSON that fits the schema.
  `{"type": "text"}` is the default. With `grammar` in the same request it is a `400`.
- A schema may use `type` (one or a list), `properties`, `required`, `items`, `enum`, `const`, `anyOf`/`oneOf`,
  `allOf` of one schema and local `$ref`s (`#/$defs/...`). Lengths, counts, `pattern`, `format` and number bounds are
  not checked.
- `/v1/messages` takes neither `grammar` nor `logit_bias`.
- A request whose last message has role `assistant` and no tool calls continues that message. The reply holds only the
  new text.
- A prompt longer than the context gets `400` with `prompt is too long: N tokens, the limit is M (the request exceeds
  the available context size; raise --ctx)`. Agents such as Pi start their compaction on it.
- The prompt follows the model's own chat template, rendered like llama.cpp's `--jinja`. See [Chat template](#chat-template)
  to use another.
- Inkling 2 with thinking off makes the reply start with the answer, except in a request that declares tools.
  Per-model thinking levels are in [MODELS.md](MODELS.md).
- `POST /tokenize` takes `{"content": "text", "add_special": false, "with_pieces": false}` and gives
  `{"tokens": [...]}`. With pieces each entry is `{"id", "piece"}`. `POST /detokenize` takes `{"tokens": [...]}` and
  gives `{"content": "text"}`.

### Replies

- The reasoning is `reasoning_content` on `/v1/chat/completions`, and a `thinking` block before the `text` block on
  `/v1/messages`. Streamed, its pieces are `thinking_delta`s, and it stops after an empty `signature_delta`.
- Tool calls come back as `tool_calls` with `finish_reason: "tool_calls"`. A streamed chat sends each call's name as
  soon as the model writes it. Models with `<function=..>` calls (Qwen3.5, Qwen3.6, Qwen3 Coder) also stream a string
  argument as it is written. Other formats and the Messages API send the arguments when the call is complete.
- Each reply carries `usage` and llama-server's `timings` block: `prompt_n`, `prompt_ms`, `prompt_per_second`,
  `predicted_n`, `predicted_ms`, `predicted_per_second`, `cache_n`, and `draft_n` and `draft_n_accepted` when the
  reply proposed speculative drafts (drafted and accepted tokens, under the names llama-server uses). llama-swap
  shows the speeds and the draft acceptance from it.
- A streamed reply sends its response head before the prompt runs. While the prompt runs, and while a tool call is
  held back, it sends the SSE comment `: keep-alive` every 15 s.

### Parallel requests

The server answers one request at a time. `serve --parallel N` (GPU) decodes up to N together. Measured speeds are in
[HOSTING.md](HOSTING.md).

- MTP drafts are off with `--parallel`. `--parallel` is lowered to the slots that fit in VRAM.
- For a model without experts each slot's KV cache starts at 512 tokens and doubles when needed, up to `--ctx`. A
  request whose cache cannot grow for lack of VRAM fails alone, or with `STRATA_KV_WINDOW=1` keeps a sliding window
  (see [K/V cache](#kv-cache)).
- From 4 requests decoding at once (16 for a model with experts), one batched forward runs them. Greedy output under
  load can then differ at near-ties from the same request run alone.
- An image request (`--mmproj`) takes a slot too. See [VISION.md](VISION.md).
- `STRATA_PIPE_DECODE=1` (off by default, experimental): on a `--device` split the cards decode for different requests at
  the same time, each request's step passing from card to card. Every request then runs the forward it would run alone,
  not the batched one.
  - It needs CUDA, a different card for each part of the split, `--parallel` above 1, and every expert in VRAM. It is not
    used with `--rpc`, dense streaming, a LoRA that stays on the host, a control vector, paged K/V, `STRATA_KV_HOST` or
    host-mapped experts. If the model cannot do it at load, a line says so and decode runs as without it.
  - It helps when two or more requests decode at once. While only one does, or an image request holds a slot, the steps
    run one after another.
  - If a card fails, the requests that were decoding get an error and their slots are cleared. If the cards cannot be
    brought back to a known state, the server ends with status 1.

### Models outside the main engine

Inkling 2, Hy4, GLM, DeepSeek, Kolibri and Gemma 4 run on their own code path, with these limits. Per-model detail is
in [MODELS.md](MODELS.md).

- One request at a time. A streamed chat that waits gets its response head after 10 s in the queue, then
  `: keep-alive` every 15 s. A refusal after that head is one `data: {"error": ...}` line.
- Greedy. `logit_bias` and `grammar` work. Inkling 2 also samples (`temperature`, `top_k`, `top_p`, `min_p`, `seed`).
  A seed repeats its text only with `STRATA_FIXED_EXPERTS=1`.
- `/v1/chat/completions` only, no `/v1/messages`. Tool calls are sent at the end.
- The slot endpoints and `/v1/vram` answer 501. `calibrate` measures their prefill chunk only.

## Prompt caching

When a request repeats the previous request's messages and adds new ones, only the new part is prefilled. The reply
reports it as `usage.prompt_tokens_details.cached_tokens`.

- Qwen3.6's template drops the think block of earlier replies, which forces a full prefill on each new user message.
  RustingStrata keeps those blocks by default. `--preserve-thinking false` follows the template.
- A request with another history, such as an agent's side request for a title, parks the conversation in host memory
  (`--cache-ram`). The next request that continues it takes it back.
- `--prompt-cache PATH` keeps the last conversation and the newest 4 parked ones over a restart or model switch.
  Pass a file for a single model, or a directory (existing, or ending with `/`) to store one
  `<model>-<hash>.stratapc` file per model path so switching models keeps each model's cache. Each file is only read
  by the same model layout, `--ctx`, `--kv`, device split and drafts on or off; an incompatible or unreadable
  existing file is left untouched.
  Snapshot version 3 checks the GGUF headers and sizes, adapter weights and KV layout. Use a new path
  for older snapshots, or if you replace weights without changing the model headers or sizes.
  With `--cache-ram 0` it parks up to 2048 MB per model.
- With customer keys, each key reuses only its own cached conversations. See [HOSTING.md](HOSTING.md).

### Context checkpoints

A hybrid model (Qwen3.5, Qwen3.6, Qwen4, Qwen3-Next: DeltaNet and attention layers) keeps the text before a
position in its recurrent state, which cannot be rewound, only restored from where it was saved. A request that
rewrites or compacts its history so that only its first part remains therefore started over from the system prompt.
The engine saves the state at chunk boundaries, every `--checkpoint-min-step` tokens (4096) while a prompt is
prefilled, at most `--ctx-checkpoints` per slot (8), and such a request starts from the last checkpoint inside the
part it keeps. The answer is the same as without checkpoints. `--ctx-checkpoints 0` turns it off.

- A checkpoint is a copy of the recurrent state in host memory, without K/V rows (they stay in the slot's cache).
  It lives in `--cache-ram` with the parked conversations, which take precedence: when a parked conversation needs
  room, the oldest checkpoint goes first. A slot keeps at most `--ctx-checkpoints`; `--cache-ram 0` keeps none.
  `STRATA_VERBOSE=1` prints a `checkpoint:` line per checkpoint with its size and time.
- The checkpoints of a slot go with the K/V rows they name: when the slot is reset, when a parked conversation is
  taken back, and when a K/V window starts. Those past the position a request starts from go with it.
- Under `--parallel`, a request goes to the slot whose state it continues the furthest, a checkpoint included, so a
  rewritten or compacted request lands on its conversation's slot. Checkpoints are taken at chunk boundaries: a
  `--checkpoint-min-step` below `--chunk` gives one every chunk.
- Not with `--rpc`, a K/V window, image prompts, or a model split over two devices under `--parallel 1` (that
  pipelined prefill takes none). Not saved to disk (`--prompt-cache`, slot files) yet.

### Slot save and restore

`serve --slot-save-path DIR` turns on llama-server's slot endpoints. They need the admin key and the main engine on
the GPU. Without the flag they answer 501.

| Request | Result |
|---|---|
| `POST /slots/0?action=save` with `{"filename": "a.bin"}` | Writes slot 0's cached prompt to `DIR/a.bin`. Answers `n_saved`, `n_written`, `timings.save_ms`. |
| `?action=restore` with the same body | Reads it back. Answers `n_restored`, `n_read`, `timings.restore_ms`. |
| `?action=erase` | Drops it. Answers `n_erased`. |

The next request whose prompt starts with the restored tokens prefills only the rest, even after a restart. A file is
only read by the same model, `--kv` and device split. A file name is letters, digits, `-`, `_` and `.`, with no
folder. Under `--parallel` the slot ids are 0 to N-1, and a slot that is answering a request is refused.

### Lend VRAM

`POST /v1/vram` with `{"reserve_mib": N}` shrinks or grows the expert cache until N MiB of the card are free, counting
what every program holds. It needs the admin key and the main engine. `null` or `{}` goes back to the `--vram-margin`
the model loaded with.

- Experts that lose their slot run on the CPU, so answers go on, slower. When the cache grows again,
  the server drops reusable in-memory prefixes and checkpoints across all slots because CPU and GPU
  experts can round differently. Active replies continue. The next request recomputes its prefix.
- The answer has `status`, `reserve_mib`, `mapped`, `expert_slots`, `expert_slots_full`, `expert_cache_mib`,
  `expert_cache_full_mib`, `vram_free_mib` and a `devices` list, or 400 with the reason.
- `mapped: true` (`STRATA_MAP_EXPERTS`, see [HIP.md](HIP.md#integrated-gpus)) means the experts are read in place
  and there are no slots to resize: the call is a no-op and only reports the memory still free.
- The cache never goes below its floor, so check `vram_free_mib` against the reserve.
- An error after the old slots are freed leaves the cache unusable. Load the model again.
- The request follows PolyStrata's `POST /v1/vram`.

## Several GPUs

```bash
rustingstrata serve --model model.gguf --gpu --device 0,1 --split 30,70
```

`--device 0,1` splits the layers over the cards in proportion to their free VRAM, so more experts stay in VRAM. The
cards run one after the other: one request gets more memory, not twice the speed of one card.

- `--split 30,70` (or `STRATA_SPLIT`) sets the share of the layers per card by hand, in `--device` order. Use it when
  one card is slower or sits on a slow PCIe link. The load prints each card's layers and its host-to-VRAM copy rate.
- An index is the same card on both backends. NVIDIA cards come first, as CUDA counts them: by default the fastest
  first, which is not the order of `nvidia-smi`. Then the other Vulkan devices, dedicated before integrated. The load
  prints the card of every index (`cuda device 1: ...` or `vulkan device 1: ...`).
- The MTP head runs on the last device. EAGLE3 heads decode without drafts on a split.
- `--backend hip` runs one device and refuses `--device 0,1`.
- `--rpc HOST:PORT` runs the first layers on a GPU in another machine. See [RPC.md](RPC.md).
- `calibrate` ignores `--split` with a note. Each device order has its own file (`strata-<model>-dev0-1.json`,
  `-dev1-0.json`), so calibrate `--device 1,0` too to compare orders.
- AMD cards clock down while the other card works. The fix is in [AMD.md](AMD.md). It took a two-card split from 44 to
  57 tok/s in one report.

### Inkling 2 on several GPUs

`--device 0,1` is opt-in for Inkling 2: the default is one card, even on a machine with two. With two cards the 24
expert layers are placed as whole slabs, and the load line says how many and where. The attention and the tail stay on
GPU 0. The kernel switches are in the [variable table](#test-and-tuning-variables).

## Page cache

Experts that do not fit in VRAM are read from the GGUF through the page cache.

| Case | What to do |
|---|---|
| ZFS with `primarycache=metadata` | Every run reads the experts from disk again. Use a file system that caches data, or a tmpfs copy. |
| btrfs with `compress` (the CachyOS default) | A model larger than RAM had about double the CPU expert time per token against XFS. The load prints a note. Copy the model into a folder marked `chattr +m` or `chattr +C` first, or onto another file system. |
| Network file system (SMB, NFS, a FUSE mount) | The file is not read ahead. `STRATA_PRELOAD=1` reads it ahead all the same. |
| Docker inside an LXC container | The memory limit is not visible. Give the Docker container its own `--memory`, or set `STRATA_PRELOAD=0` and, on ZFS, `STRATA_DIRECT_ROWS=1`. |

- Model files that fit in RAM with 4 GiB to spare are read into the page cache in the background from the start. On
  Linux the RAM is the cgroup's memory limit when that is lower: a container, or a systemd unit with `MemoryMax`.
- A file that holds only the Qwen3.8 Flash-Next n-gram table (27 GB) does not count toward the size. On ZFS, when the
  model does not fit in RAM, the rows of that table are read with `O_DIRECT`.
- `--ple-rows` sets where the rows of an n-gram table come from (Qwen4's last shard, Qwen3.8 Flash-Next's table).
  `auto` is the rule above. `ram` reads the table into the page cache in the background at load, when the model and the
  table fit with 4 GiB to spare. Otherwise rows load on demand. On Windows, `serve` starts warming the mapped
  table after GPU upload and warm-up. It checks available RAM every 16 MiB and stops if the remaining table
  would leave less than 4 GiB available. The table stays file-backed even with `--arena`. On Windows, both
  `auto` and `disk` use the file cache on demand. On Linux, `disk` uses `O_DIRECT` to bypass the page cache.
  To cache recently read rows, set `STRATA_PLE_CACHE_MB` to a budget in MiB per direct-read table, for example
  `STRATA_PLE_CACHE_MB=32`. The cache includes its metadata in the budget. Zero disables it.
  Qwen4-35B-A3B UD-IQ2_XXS (11.5 GB table) on a GTX 1660 SUPER with a Ryzen 7 5700X, 32 GB of RAM and a PCIe 4.0 NVMe
  drive, `--ctx 65536 --kv q8 --chunk 2048 --mtp 1`, two runs each against `ram` with the table already read in: a
  28K-token prompt prefilled about 6% slower (400 against 424 tok/s) and decode was 2-3% slower (59 against 60.5 tok/s
  after a short prompt, 50.0 against 51.3 after the 28K one), with about 2 GB read from the drive for 30K tokens. The
  models tab and `/api/load` (`ple_rows`) set it for the next load, a `--router` section for its model.
- A model that does not fit is not read ahead, so `serve` runs one untimed 512-token prefill at load for every model
  with routed experts. The log says `warm-up: ... s`.
- `STRATA_HUGEPAGE=1` made decode slower on a model larger than RAM (about 69-78 against 115 tok/s). Leave it off there.

## Test and tuning variables

The model-specific name wins if both names are set. Existing scripts can keep using the old names.

| Shared name | Model-specific names | Meaning |
|---|---|---|
| `STRATA_DUMP` | `STRATA_DS_DUMP`, `STRATA_GLM_DUMP`, `STRATA_G4_DUMP` | Directory for tensor dumps on models with these hooks. Dumping can change prefill chunking. |
| `STRATA_FORCE` | `STRATA_GLM_FORCE`, `STRATA_G4_FORCE` | File of comma-separated token IDs for teacher forcing. |
| `STRATA_TOP5` | `STRATA_GLM_TOP5`, `STRATA_G4_TOP5` | Print the top five log probabilities each step when set, including when set to 0. |
| `STRATA_SPEC` | `STRATA_MUSE_SPEC`, `STRATA_RAON_SPEC` | Set to 0 to disable drafting in Muse or Raon. |

| Variable | What it does |
|---|---|
| `STRATA_VK_F16_ACC=1` | Experimental FP16 partial sums for Vulkan `gemm_f_mm`. This can change logits. Disabled with `--llama-numerics` or without shaderFloat16. |
| `STRATA_CUDA_BLAS=1` | Try cuBLAS on Ampere and newer for dense prefill chunks of at least 1024 tokens (BF16) or 2048 tokens (Q4_0, Q4_K, Q5_K, Q6_K, Q8_0). Uses FP16 inputs and FP32 accumulation, which can change greedy tokens. Reserves 128 MiB of scratch per active CUDA backend plus cuBLAS overhead. Falls back to native kernels if cuBLAS or scratch is unavailable. Leave unset for parity. Disabled with `--llama-numerics`, `STRATA_MMQ` or kernel profiling. |
| `STRATA_KPREFILL=1` | Reuse packed tiles and batch short tails in supported CPU K-quant prefill kernels. |
| `STRATA_Q8O=1` | Try Q8_0 activation kernels for CPU experts. This can change greedy tokens. Leave it unset for parity checks. |
| `STRATA_VK_ATTN_ADAPTIVE=1` | Size Vulkan prefill attention slices from measured GPU timings. |
| `STRATA_VK_ATTN_DOTK=1` | Quantize queries for int8 dot products in supported Vulkan prefill kernels. This can change greedy tokens. Leave it unset for parity checks. See [AMD.md](AMD.md). |
| `STRATA_VK_FAST_SUM=1` | Use native subgroup sums on Intel Vulkan. This changes rounding. `--llama-numerics` disables it. |
| `STRATA_VK_F16_TRUNC=1` | Only `tests/kernels.rs` reads this. It makes the reference round f16 values toward zero for Vulkan drivers that do so. Any value enables it, including `0`. Unset it to turn it off. It has no effect on inference. |
| `STRATA_ATT_GQA_MIN=N` | GPU decode attention switches to its long-context kernel at position N (default 2048; 0 = always). A test for drivers that print garbage from about 2048 tokens on. On AMD cards with the AMD driver (not RADV) decode never switches to the long-context kernel; setting this variable turns that off. |
| `STRATA_QSA_STATS=1` | Log each QSA prefill chunk by first layer and position. `gather_layers` counts layers that invoked gather. `gather_chunks=X/Y` counts chunks with at least one such layer out of all chunks on that part since load. Take differences around a request to exclude warm-up. |
| `STRATA_CUDA_QSA_GATHER=N`, `STRATA_CUDA_QSA_GATHER=auto` | CUDA QSA prefill only: from prompt position N on, eligible selected cells go through the gather kernel instead of the tile sweep. Unset or `0` keeps masked attention. `auto` resolves the model's QSA `idx_top_k` times `STRATA_CUDA_QSA_GATHER_FACTOR`; a missing top-k or overflow keeps gather off. Experimental, measure other models and GPUs before use. |
| `STRATA_CUDA_QSA_GATHER_FACTOR=N` | The `auto` multiplier (default 50), read only when the gather threshold is `auto`. A numeric threshold keeps precedence. |
| `STRATA_CHUNK_MIN=N`, `STRATA_CHUNK_MAX=N` | `--chunk dynamic`: tokens the buffer holds at rest (default 256, at most `--ctx`) and the most it grows to for a prompt (default 16384, at most `--ctx`); values under 64 are ignored. A longer prompt is prefilled in several passes, and more of them when the host buffer caps the growth. |
| `STRATA_STAGE_EARLY=N`, `STRATA_STAGE_EARLY_SCALE=1` | Prefill (HIP): copy up to N of the next layer's predicted missed experts on a copy queue of their own while its attention or DeltaNet runs; with `_SCALE`, N is the window at a 16384-token chunk and shrinks with the chunk. `448` with `_SCALE` gave +5 % prefill on Qwen3.8-Flash-Next with `--chunk dynamic` (8K and 32K); without `_SCALE`, 448 slowed a `--chunk 4096` run by 4-6 %. Unset: no early copies on HIP. |
| `STRATA_CPU_PREFILL_CHUNK` | Tokens per `--fast-cpu` prefill chunk (default 32). |
| `STRATA_CPU_PREFETCH=1` | The thread that reads missed experts ahead from the drive starts before the CPU workers are pinned (`--pin`), and runs even when the model is taken to fit in RAM. `0`: no such thread. |
| `STRATA_CPU_SHARED_INT=1` | `--fast-cpu`: the shared integer path also for the Q and IQ types with their own kernels. |
| `STRATA_EXPERT_TIERING=1` | CPU experts: those already in the page cache are computed first, while the drive reads the others. Same bits. Linux only, and only for a model file the user may write: otherwise `mincore` reports every page as cached and nothing changes. |
| `STRATA_ROW_PF=BYTES` | CPU experts: request a weight row this many bytes before it is needed (1568 is a tested value). x86-64. |
| `STRATA_IQ3_FAST=1` | CPU experts of IQ3_XXS, IQ2_XXS and (AMD only) IQ3_S files on a CPU with AVX2 but without AVX-512: unpack a block's signs and scales together, and once for 2 or 3 tokens of a draft check. Same bits. |
| `STRATA_FORCE_AVX2=1`, `STRATA_IQ3_FAST_ALL=1` | For tests: the AVX2 kernels on a newer CPU, and the IQ3_S kernel of `STRATA_IQ3_FAST` on a CPU that is not AMD. |
| `STRATA_PTQ1_REPACK=0` | Keeps the file's PTQ1_0 layout: no RAM copy, slower. |
| `STRATA_AVX512=1` | AVX-512 kernels for CPU experts, in a build for a CPU with AVX-512 VNNI and VBMI. Not in the release binaries. Greedy output can change at a near tie. |
| `STRATA_NO_AVXVNNI=1` | Stock AVX2 K-quant kernels on a CPU that has AVX-VNNI and no AVX-512VL. `calibrate` measures this and writes `avx_vnni` to the calibration file; the variable wins over the file. |
| `STRATA_AVXVNNI_VARIANT=dpwssd` | Bit-exact AVX-VNNI scale path. Unset keeps the default packed path. |
| `STRATA_TQ_F32=1` | f32 kernel for the CPU experts of trellis files (Gyro TQ2_T, TQK6, TQK7). Slower, and greedy output differs. |
| `STRATA_DFLASH_Q8=1` | Writes and reads `model-dflash-q8_0.gguf` for a converted DFlash draft. |
| `STRATA_DFLASH_RECONVERT=1`, `STRATA_DFLASH_BLOCK=N` | Converts the DFlash checkpoint again. Fixes the DFlash block size. |
| `STRATA_BATCH_MIN` | Requests decoding at once from which `--parallel` uses the batched forward. |
| `STRATA_PIPE_DECODE=1` | `--parallel` on a CUDA `--device` split: the cards decode for different requests at the same time. See [Parallel requests](#parallel-requests). |
| `STRATA_VISION_CPU=1` | Keeps the image encoder on the CPU with `--gpu`. See [VISION.md](VISION.md). |
| `STRATA_IMAGE_MIN_TOKENS=N`, `STRATA_IMAGE_MAX_TOKENS=N` | Image token budget. A smaller image is scaled up to at least N tokens, a bigger one down to at most N. See [VISION.md](VISION.md). |
| `STRATA_VERBOSE=1` | Prints the developer lines: what the driver offers, memory details, worker counters. Add them to a bug report. |
| `STRATA_WARMUP=0` | Skips the warm-up prefill of `serve`. |
| `STRATA_PRELOAD` | `1` forces the background read of the model files, `0` turns it off. |
| `STRATA_PRELOAD_PLE=1` | Reads a separate PLE n-gram table shard sequentially into the evictable OS page cache in the background when the model and the table fit in RAM with 4 GB to spare, so decode does not wait on the drive for table rows. `--ple-rows` decides instead of it: `ram` reads the table in, `disk` and `auto` do not. |
| `STRATA_PLE_RANDOM=0` | Keeps the old rule for the n-gram table: `MADV_RANDOM` only when the model does not fit in RAM. By default the table always gets it (not when `--ple-rows ram` or `STRATA_PRELOAD_PLE` reads it in), because each row fault read a read-ahead window and pushed the prompt's rows out of the page cache. |
| `STRATA_PLE_AHEAD=0` | Does not read the n-gram table rows of a whole prompt ahead of its prefill chunks. By default a background thread pulls them into the page cache while the chunks run. |
| `STRATA_PLE_TILE=N` | Qwen3.8 Flash-Next prefill: runs the PLE block N rows at a time, so its temporaries take N rows of the prefill buffer instead of the whole chunk (about 34 % less buffer per token). With `--chunk dynamic` the saved VRAM becomes expert slots. The output is bit-identical. Default 0 (off); 1024 was the value measured. |
| `STRATA_DIRECT_ROWS` | `1` reads n-gram table rows with `O_DIRECT` on any file system, `0` never. `--ple-rows` decides instead of it: `disk` as `1`, `ram` as `0`, `auto` as unset. |
| `STRATA_HUGEPAGE=1` | Asks for huge pages on the model map. |
| `STRATA_KV_HOST=all`, `STRATA_KV_HOST=N` | The KV cache in host RAM: every attention layer, or those from block N on (counted from 0). CUDA, HIP and Vulkan (GPU reads over PCIe; no CPU decode attention). The `--kv-host` flag overrides it. See [KV cache in host RAM](#kv-cache-in-host-ram). |
| `STRATA_HA_THREADS=N` | Threads of the CPU decode attention over a host-RAM KV cache. Default: every logical core. |
| `STRATA_HA_NO_STAGE=1` | Prefill reads a host-RAM KV cache over PCIe instead of a VRAM copy. |
| `STRATA_HA_MAILBOX=1` | The CPU attention waits on a spinning thread instead of a stream host function (measured the same). |
| `STRATA_HA_PROF=1` | Prints the CPU attention's time per call every 320 calls. |
| `STRATA_COLD_KEEP=1` | Marks bytes copied to VRAM reclaimable instead of dropping them from the page cache. |
| `STRATA_CUBIN_CACHE_DIR` | unset: `XDG_CACHE_HOME`/`LOCALAPPDATA`/`~/.cache` + `rusting_strata` | Directory for CUDA NVRTC cubins only; an empty value is unset. It does not move calibration, routing profiles or HIP paths. The key and the NVRTC version/architecture guards are unchanged. See [Calibration](#calibration). |
| `STRATA_ADAPT_EVERY`, `STRATA_ADAPT_SWAPS` | How `serve` learns the expert placement from the reply. Default: 16 swaps every 16 tokens, or 64 every 8 when `STRATA_MLOCK_EXPERTS=1` locked the experts' pages (the log says `expert pages: locked`). |
| `STRATA_PREFILL_PROTECT=0` | Lets a prompt place experts freely. By default a prompt in `serve` moves at most 10% of the expert slots. |
| `STRATA_RESET_COUNTS=1` | Turns that `serve` behaviour on for other commands. |
| `STRATA_INKLING2_MODEL` | Path to the GGUF for `tests/inkling2_forward.rs` only. |

Inkling 2:

| Variable | Default | What it does |
|---|---|---|
| `STRATA_DS_FAST_KERNELS` | `auto` | `auto`: fast kernels only with more than one device. `1` forces them on one card, `0` off on two. |
| `STRATA_DS_PLAIN_FIRST` | unset; `chat`/`serve`/`bench` set `1` | Keeps the plain weights on GPU 0. |
| `STRATA_DS_PF_TOKENS` | 2048 one card, 512 two | Tokens of one prompt chunk (at most 2048). |
| `STRATA_DS_KV_TOKENS` | `--ctx` | KV rows GPU 0 must still be able to take before it gives up a slab. |
| `STRATA_DS_PROF` | unset | Prints `inkling2: preloaded N/24 ...` and the per-chunk profile. |
| `STRATA_DS_NO_AFFINITY` | unset | Picks the GPU per expert instead of per stacked tensor. |
| `STRATA_DS_NO_SEG_GRAPH` | unset | Does not capture the segmented decode graph. |
| `STRATA_CTRL_TILE` | follows `FAST_KERNELS` | `0` forces the per-token controllers. |
| `STRATA_DS_ATTN_OLD`, `STRATA_DS_ATTN_KP4` | off | `1` selects the old, or the four-query, attention kernels. `OLD` wins over the Q8 switches. |
| `STRATA_DS_ATTN_Q8_SHARED`, `STRATA_DS_ATTN_Q8_HD128` | on | CUDA Q8 attention kernels for head dimension 128, prefill and decode. `0` turns one off. |
