# Vision: image input

`generate`, `chat` and `serve` take images, on the CPU and on the GPU. The model needs its projector file (an mmproj
GGUF). The general flag reference is in [USAGE.md](USAGE.md).

## Models that take images

| Model | Checked with |
|---|---|
| [MiniCPM-o 5.5](MODELS.md#minicpm-o-55) (`minicpmo5`) | OpenBMB F16 vision encoder with mixed Q3 text weights, including multi-image and sampled video input |
| Qwen3-VL projectors (`qwen3vl_merger`) | `qwen3.5-2b` with `qwen3.5-2b-mmproj.gguf`, and the Qwen3.6-35B-A3B mmproj |
| Qwen3.8 Flash-Next (`qwen4exp`, same projector, `projection_dim` 2560) | unsloth's UD-IQ2_XS with `mmproj-F16.gguf` |
| Agnes-3.1-Flash (`qwen4exp`, same projector) | not run here; the file needs a converter that maps `AgnesMoeForConditionalGeneration` onto the `qwen4exp` vision tower |
| Gemma 4 (`gemma4v`) | the `gemma-4-26B-A4B` mmproj-F16 |
| Gemma 4 unified (`gemma4uv`) | the `gemma-4-unified-0.8B-tiny` mmproj-f16 with its Q2_K text GGUF |
| Inkling 2 | the Inkling 2 mmproj-F16 |
| NemoChonk Nano (`pixtral`) | BF16 projector made by llama.cpp's converter, against Mistral's formulas in FP32 |
| DeepSeek-V4.1-Flash-1214 (`deepseek41v`) | AtomicChat BF16 projector against PyTorch, synthetic decoder tests |

DeepSeek needs the 1214 text shards and matching projector. The older 1017 text weights lack the image routing bias.
Use `--image` on the first chat turn or send `image_url` blocks to `/v1/chat/completions`. The server recomputes
image prompts so different images of the same size cannot share stale attention state. Video is unsupported.
The default limit is 1024 tokens per image, including a start token, one newline per row and an end token.

Run the projector check with the [AtomicChat GGUF](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF).

```bash
STRATA_DS_MMPROJ=mmproj-DeepSeek-V4.1-Flash-1214-BF16.gguf cargo test --release --test vision deepseek41v_projector
```

NemoChonk Nano takes images in all three commands, in `serve` in user and tool messages, without video. An image keeps its size up to
1540 pixels on its longest side, which is 3025 tokens for a square, plus one for each line but the last and an end token
(`STRATA_IMAGE_MAX_TOKENS` lowers that). It is prepared as mistral-common does it: turned as its EXIF orientation says, area
averaging, transparent areas over white. A `data:` image travels in the request body, which `--max-body` limits (8 MiB by default, so
about 6 MB of image). The projector is not part of the model's file: `convert_hf_to_gguf.py <release> --mistral-format --mmproj` makes it.
With `--gpu` the encoder runs on the card. It takes up to 0.93 GB of VRAM during an image, which the expert cache lends it.

- CUDA (RTX 30 and later), HIP and Vulkan with Mesa's RADV driver have kernels for it. An image of 1540 x 1540 takes a second on an RX
  9070 XT. The weights (3.3 GB) stay in RAM where at least 3 GB more are free; else they are made ready from the file for each
  image, which takes a second or two longer.
- Other cards, NVIDIA with Vulkan among them, take its products and attentions one by one, and the host does the rest. The rows are as
  exact, but it is slow: 16 s for 1120 x 560 and 87 s for 1540 x 1540 on an RTX 3060, 59 s for 1120 x 560 on a Steam Deck.
  `STRATA_IMAGE_MAX_TOKENS` helps there.
- Without `--gpu` the CPU takes 33 s and 5 minutes for these two (12 threads).

Not tested: RX 7000. Its driver offers the same 16 x 16 matrices, and at the start a test asks where it keeps their elements
(`layout_test`). If they are where the RX 9070 XT has them, the kernels for it run; if not, the slow way does.

The target is the whole Qwen family: `qwen35`, `qwen35moe`, `qwen4exp`, `qwen3next`, `qwen3`, `qwen3moe`.

## Commands

```bash
# The first mmproj*.gguf next to the model is used
rustingstrata generate --model model.gguf --image photo.png --prompt "Describe this picture: <image>"

rustingstrata chat --model model.gguf --mmproj mmproj.gguf --image photo.png

rustingstrata serve --model model.gguf --mmproj mmproj.gguf --gpu
```

| Flag | Default | Meaning |
|---|---|---|
| `--image SRC` | none | A file path, a data URL or an `http(s)` URL. Repeatable. |
| `--mmproj FILE` | the first `mmproj*.gguf` next to the model | The projector file. `none` loads no projector. |

- In `generate`, each image goes where the prompt has `<image>`. Without `<image>`, all images go before the prompt.
- `generate` is raw completion. A chat-tuned Gemma 4 needs its template in `--prompt`, or use `chat`.
  NemoChonk goes on writing from the bare prompt; for an answer to a question give it the template too:
  `--prompt '[MODEL_SETTINGS]{"reasoning_effort": "low"}[/MODEL_SETTINGS][INST]<image>What is this?[/INST]'`.
- `chat` and `serve` use the model's `tokenizer.chat_template`. `--think` turns Gemma 4 thinking on.
- Image files are png, jpeg or webp.

## Server requests

`serve` reads OpenAI `image_url` parts and Anthropic `image` blocks (base64 or URL):

```json
{"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}}
{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "..."}}
```

The chat page has an attach button, paste and previews. It sends `image_url` parts with the message.

`serve` keeps encoded images in a 512 MiB LRU cache, skips encoding images already covered by the KV prefix cache, and
reads only image headers on `POST /v1/messages/count_tokens` without running the vision encoder.

An `http(s)` image is fetched only from a public address:

- Loopback, private, link-local, 100.64.0.0/10 and reserved addresses are refused. This also holds for IPv4-mapped,
  NAT64 and 6to4 IPv6 addresses, and for every redirect.
- With `HTTP(S)_PROXY` or `ALL_PROXY` set, the download goes through the proxy (`NO_PROXY` applies). Redirects are not
  followed then.
- The proxy resolves the host again. A DNS answer that changes after the check is not caught.

## GPU

With `--gpu` the encoders (Qwen3-VL, Gemma 4, Inkling 2) run on the GPU, with CUDA or Vulkan. HIP runs Qwen3-VL's (Qwen4's projector) and NemoChonk's on the GPU, and the others were not run there.

- A 1024x768 image with the Qwen3.6-35B-A3B mmproj-BF16 on the RTX 3060 encodes in 4.1 to 4.5 s with CUDA and 3.8 to
  4.7 s with Vulkan, against 24 s on the CPU (12 threads).
- When GPU 0 has less free VRAM than the encoder needs (for example with `--vram-margin 0`), an MoE model's expert
  cache is temporarily shrunk while images encode and restored afterward.
- An operation that fails on the GPU for an unsupported shape or kernel is reported once and stays on the CPU for the
  rest of the run. A transient out-of-VRAM failure falls back to the CPU for that image and retries the GPU once VRAM
  is free.
- The GPU encoder rounds differently, so its embeddings differ slightly from the CPU ones.

## Video input (prototype)

`generate` and `chat` take one video per run with `--video FILE` (a local file, not together with `--image`). The
video goes where the prompt has `<video>`, else before it; `chat` attaches it to the first turn. Only
`qwen3vl_merger` projectors are supported. `serve` takes video in requests, see below.

- `ffmpeg` and `ffprobe` must be on `PATH`. The file is read through the `file`/`pipe` protocols only.
- Frames are sampled at 2 fps, clamped to 4..768 frames, and resized with the Qwen3-VL video rule (keep the aspect
  ratio, align to 32, shortest edge 4096 pixels).
- Every group of two frames is encoded as one image token group: `v.patch_embd.weight` on the first frame,
  `v.patch_embd.weight.1` on the second. A lone last frame is encoded like a still image.
- Each group is preceded by its timestamp, `<%.1f seconds>`, the midpoint of its two source-frame times; the text
  around the video is tokenized separately.
- Token cost follows 2 fps and the resize: 10 s of 720p is about 8800 tokens.

### Video in `serve`

`serve` reads the content parts llama.cpp's server does, on `/v1/chat/completions`:

```json
{"type": "video_url",   "video_url":   {"url": "data:video/mp4;base64,..."}}
{"type": "input_video", "input_video": {"url": "https://example.com/clip.mp4"}}
{"type": "input_video", "input_video": {"data": "<raw base64>"}}
```

- A source is a `data:` URL, an `http(s)` URL or, in `input_video.data`, raw base64. A file path or `file://` is
  refused with a `400`. llama.cpp's `--media-path` is not implemented.
- An `http(s)` video is fetched only from a public address (the image rule), at most 128 MiB;
  `STRATA_VIDEO_MAX_BYTES` changes the cap. A download that takes over 30 s is cut off.
- A `data:` video travels in the request body, which `--max-body` limits (8 MiB by default, so about 6 MB of video):
  raise it, or send a URL. Decoding has no time limit of its own; it holds the request's slot until it is done.
- The prompt layout, sampling (2 fps, 4..768 frames) and frame sizing are llama.cpp's for Qwen3-VL, so the token
  count matches. A video and images may share a request. The Anthropic `/v1/messages` route has no video block.
- Each group of the video is cached under its own key, so a repeated video is not decoded or encoded again and
  the KV prefix cache covers it like an image. The size and stamps of a video are probed once and kept for 32 videos.
- `POST /v1/messages/count_tokens` probes the video with ffprobe but does not decode its frames.
- Gemma 4 takes the same request parts, with llama.cpp's generic layout for a projector that has no video template:
  ffmpeg resamples to `STRATA_VIDEO_FPS` (4 by default) at the video's own size, `Video:` comes first, each frame is
  its own image, and a `[XmY.YYs]` mark follows the first frame at or past each 5 s. The frames of one video may
  take at most `STRATA_VIDEO_MAX_TOKENS` (half the context by default): a longer video gets a lower rate, and a
  frame that alone is over the limit gets a `400`. The limit depends only on the server, so a video in the history
  gives the same tokens every turn. Frames are encoded on every request; Gemma 4's `serve` has no image cache.
  To check whether it can reuse the KV prefix, it retains up to 64 MiB of projector rows.
- Not done: video in `generate` and `chat` for Gemma 4, `--video-fps` as a flag (an environment variable for now),
  the `video` entry in the models' input modalities, and a video button on the chat page. Qwen3-VL stays at 2 fps,
  as in llama.cpp, whatever `--video-fps` says.

## Limits and errors

- Without a projector, `serve` answers an image request with a `400` that names `--mmproj`.
- Gemma 4 in `chat` and `serve` decodes greedily. Its `serve` rejects tools and answers on `/v1/chat/completions`
  only.
- A Qwen3-VL image is resized with its aspect ratio kept, to a pixel count in `[8*32*32, 4096*32*32]`.
  A 1920x1080 screenshot is not scaled down; it takes about 2000 tokens. `STRATA_IMAGE_MIN_TOKENS` and
  `STRATA_IMAGE_MAX_TOKENS` change the range: more tokens show small text better but cost prefill time and context.
- A Gemma 4 image takes at least 40 tokens: a 64x64 image grows to 336x336.

## Not working or planned

- GLM-4V and DeepSeek-OCR projectors are rejected. RustingStrata has no matching text forward for them.
- DeepSeek V4.1-Flash-1017 and GLM-5.3 take text only.
- Audio projectors are out of scope.

## Environment variables

| Variable | Meaning |
|---|---|
| `STRATA_VISION_CPU=1` | Keep the whole image encoder on the CPU. |
| `STRATA_ALLOW_PRIVATE_IMAGE_URLS=1` | Turn the address check off, for a trusted local setup. |
| `STRATA_VIDEO_MAX_BYTES` | Largest video a `serve` request may carry, in bytes. Default 134217728. |
| `STRATA_VIDEO_FPS` | Gemma 4 `serve`: frames a second taken from a video. Default 4. |
| `STRATA_VIDEO_MAX_TOKENS` | Gemma 4 `serve`: most tokens one video may take. Default half the context. |
