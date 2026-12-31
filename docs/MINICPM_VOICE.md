# MiniCPM-o 5.5 voice

`rustingstrata voice` can read text into a WAV file or run an experimental duplex session over PCM pipes.
The language model, Whisper input encoder, semantic projector and 20-layer speech decoder run in Rust.
An optional shared library runs OpenBMB's Token2Wav flow model and causal HiFT vocoder in the same process.
This uses the model's bundled voice prompt. No external speech service or second language server is needed.

## Files

Download the regular language GGUF and the following files from
[OpenBMB](https://huggingface.co/openbmb/MiniCPM-o-5_5-gguf). Keep the subdirectories next to the language GGUF.

```text
MiniCPM-o-5_5-mix_q3gud_im.gguf
audio/MiniCPM-o-5_5-audio-F16.gguf
tts/MiniCPM-o-5_5-tts-F16.gguf
token2wav-gguf/encoder.gguf
token2wav-gguf/flow_matching.gguf
token2wav-gguf/flow_extra.gguf
token2wav-gguf/causal_hift.gguf
token2wav-gguf/prompt_cache.gguf
```

Only duplex needs the audio encoder. The speech GGUF already contains the semantic projector.

## Build the waveform backend

The following Linux commands use CMake, a C++17 compiler and a pinned revision of
[llama.cpp-omni](https://github.com/tc-mb/llama.cpp-omni/tree/b864b076bab6f0bf1042f47d2a95d5c3f22bda5d).
The adapter links the upstream Token2Wav sources and ggml. Keep the upstream MIT license with distributed builds.
Only pass a library you trust to `--voice-lib`. It runs native code with the engine's permissions.

```sh
cargo build --release --locked
git clone https://github.com/tc-mb/llama.cpp-omni.git target/omni
git -C target/omni checkout b864b076bab6f0bf1042f47d2a95d5c3f22bda5d
cmake -S tools/minicpm-voice -B target/voice -DCMAKE_BUILD_TYPE=Release \
  -DOMNI_SOURCE="$PWD/target/omni"
cmake --build target/voice -j4
export VOICE_LIB="$PWD/target/voice/librusting_voice.so"
export MODEL=/path/to/MiniCPM-o-5_5-mix_q3gud_im.gguf
```

For CUDA, add `-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86` to the configure command on an RTX 3060.
Choose your card's architecture on other devices. Then add `--voice-device cuda` at runtime.

For Vulkan, install the Vulkan development headers and loader, glslc and SPIRV-Headers.
Add `-DGGML_VULKAN=ON` to the configure command and rebuild the adapter. For example,
to run both the language model and speech on Vulkan, use

```sh
rustingstrata voice --model "$MODEL" --voice-lib "$VOICE_LIB" \
  --gpu --backend vulkan --voice-device vulkan --ctx 2048 --mtp 0 \
  --text "The quick brown fox jumps over the lazy dog." --output reply.wav
```

Speech defaults to CPU. The language model uses its own `--gpu --backend` flags.
For duplex, use the same `--voice-device vulkan` selection to accelerate audio input,
speech decoding and waveform generation.

## Read text

```sh
target/release/rustingstrata voice --model "$MODEL" --voice-lib "$VOICE_LIB" \
  --gpu --backend cuda --text "The quick brown fox jumps over the lazy dog." --output reply.wav
```

The input is limited to 512 tokens. The output is mono 24 kHz PCM16. Omit `--output` to pipe raw PCM.
Speech timings on stderr measure synthesis from the conditioned text rows. They exclude loading and the
language forward that prepares the rows.

## Duplex audio

Use headphones so the microphone doesn't pick up the reply. On Linux with ALSA, try

```sh
arecord -q -t raw -f S16_LE -c 1 -r 16000 | \
  target/release/rustingstrata voice --model "$MODEL" --voice-lib "$VOICE_LIB" \
    --gpu --backend cuda --duplex --ctx 8192 | \
  aplay -q -t raw -f S16_LE -c 1 -r 24000
```

The engine reads one second of mono 16 kHz signed little-endian PCM per unit, including silence.
It keeps the language KV state and asks the model whether to listen or speak. Output runs on a separate
thread. A new sound above the activity threshold after a quiet unit cancels pending speech. Audio already
buffered by the player may still play. The session restarts its language context when `--ctx` fills.
Use a quiet input and keep feeding silence while waiting for the reply. EOF drains pending speech.
This interface handles audio over local pipes. It does not expose a WebSocket endpoint, live video or
voice cloning. Latency depends on the voice backend and available memory.

## Time a reply

For a repeatable microphone-free check, record a short question in mono 16 kHz PCM16 WAV.
The script warms up with a silent second, sends one second of input per second and appends five seconds
of silence. It reports the time from the last input sample above amplitude 800 to the first returned
PCM bytes. This includes packetization, model decisions and synthesis. It excludes playback buffering.
A negative value means the model answered before the question ended. Listen to the result to check quality.

```sh
OMP_NUM_THREADS=5 RAYON_NUM_THREADS=6 python3 tools/minicpm-voice/bench_duplex.py \
  question.wav reply.wav target/release/rustingstrata voice --model "$MODEL" \
  --voice-lib "$VOICE_LIB" --voice-device cuda --gpu --backend cuda \
  --threads 6 --ctx 2048 --mtp 0 --cache-ram 0
```

With a GPU language model and GPU speech, expert placement leaves an extra 2816 MiB for text to speech
or 4096 MiB for duplex on top of any requested VRAM margin. GPU speech uses device 0.
See the [RTX 3060 measurements](results/minicpm-bench.md).
