# Compare RustingStrata with another engine

How to produce a benchmark entry, and the commands to run beside llama.cpp on your own machine.
What the published tables measure is in [BENCHMARKS.md](../BENCHMARKS.md); the runs themselves are in
[results/](../results/).

Use the same GGUF on the same machine. Start with a dense model that fits on one GPU, such as Qwen3-0.6B
Q8_0. The first example compares raw text generation. The second checks the next token each engine picks
when both see exactly the same token IDs.

## Generate from the same prompt

Run these Bash commands from the RustingStrata checkout. Set `M` to your file and `L` to the directory
containing a CUDA build of llama.cpp. The flags below are those of the build the release this shipped
with; check `llama-completion --version` against them.

```bash
cargo build --release --locked
M="$HOME/models/Qwen3-0.6B-Q8_0.gguf"
L="$HOME/llama.cpp/build/bin"
export LD_LIBRARY_PATH="$L:${LD_LIBRARY_PATH:-}"
P='The capital of France is'

git rev-parse HEAD
"$L/llama-completion" --version
sha256sum "$M"

target/release/rustingstrata generate --model "$M" --prompt "$P" \
  --gpu --backend cuda --ctx 4096 --chunk 512 --kv f16 --threads 6 \
  --fixed-experts --llama-numerics --temp 0 --repeat-penalty 1 -n 32 \
  >target/strata.txt 2>target/strata.log

"$L/llama-completion" -m "$M" -p "$P" -ngl 99 -c 4096 -b 512 -ub 512 \
  -ctk f16 -ctv f16 -t 6 --temp 0 --repeat-penalty 1 -n 32 \
  --no-conversation --no-display-prompt --color off --verbose \
  >target/llama.txt 2>target/llama.log

grep -E 'cuda device|GPU memory|settings|prompt .* tok' target/strata.log
grep -E 'offloaded|n_ctx +|temp =|eval time' target/llama.log
diff -u target/strata.txt target/llama.txt
```

A llama.cpp server works too: start `llama-server -m "$M" -ngl 99 -c 4096 -ctk f16 -ctv f16 -t 6 -np 1`,
then POST the same text without a chat template to `/completion`
(`{"prompt":..."n_predict":32,"temperature":0,"repeat_penalty":1,"cache_prompt":false}`) and compare
`content`, `tokens_evaluated` and `timings`.

Check the logs before comparing the text or speed.

- Confirm both used the intended GPU. Look for the number of layers actually offloaded in llama.cpp.
  A CPU-only build can accept `-ngl 99` and still run on the CPU.
- Both commands use raw text, a 4096-token context, f16 K and V, six host threads, greedy decoding and
  a limit of 32 new tokens. Check the prompt counts. A chat template, a leading special token or a trailing
  newline can change the input. The CLIs can also print different final newlines.
- `--chunk 512` and `-b 512 -ub 512` set comparable prefill limits. Each engine chooses its own kernels.
  `--fixed-experts` keeps MoE placement from adapting in RustingStrata. `--llama-numerics` brings some
  calculations closer to llama.cpp. Neither guarantees identical output. One different token changes the
  input to every following step.

For timing, use a longer prompt, warm up each engine and repeat the runs separately with verbose logging
off. Compare RustingStrata's prompt and generation rates with llama.cpp's prompt eval and eval rates
separately. Check the denominators. A 32-token reply can show 31 eval runs because prefill predicts the
first token. Include the logs, model hash, build versions, GPU, and any environment overrides when sharing
results. For MoE models also report how many experts each engine kept on the GPU.

## Check the same token IDs

Keep the variables above. Start a single-slot server in the same shell and wait for it to be ready.
This example needs enough memory for both engines at once. Stop the server before timing either engine.

```bash
"$L/llama-server" -m "$M" -ngl 99 -c 4096 -b 512 -ub 512 -ctk f16 -ctv f16 \
  -t 6 -np 1 --host 127.0.0.1 --port 18271 >target/llama-server.log 2>&1 &
server_pid=$!
```

```bash
curl -fsS http://127.0.0.1:18271/health
D=$(mktemp -d target/compare.XXXXXX)
python3 -I tools/parity.py "$M" --port 18271 --limit 2 --n 8 \
  --ref "$D/ref.json" --alt "$D/unused.json" --tag "${D#target/}" \
  --extra="--gpu --backend cuda --ctx 4096 --chunk 512 --kv f16 --threads 6 --fixed-experts --llama-numerics"
kill "$server_pid"
wait "$server_pid"
```

[parity.py](../../tools/parity.py) takes two prompts from [prompts.json](../../tools/prompts.json), gets up to
eight greedy tokens each from llama.cpp and passes the prompt and continuation IDs to RustingStrata
`score`. At each position both engines see the same prefix, even after a disagreement. This tests different
prompts from the single sentence above.

The fresh directory prevents reuse of an old reference or an alternate batch result. Read `TOP1 AGREEMENT`
and each prompt's `first_miss` (zero-based). The script exits with an error below 99% agreement.
Increase `--limit` and `--n` for a longer check. Use a fresh directory whenever the model or reference build changes.

## Compare prompt and decode speeds

Use the same model, GPU and thread count as above. Pick a GPU from `"$L/llama-bench" --list-devices`.
The example uses CUDA device 0, a 512-token chunk, f16 KV and no MTP. Close other GPU workloads first.

```bash
lengths=128,512,2048,4096,8192
target/release/rustingstrata bench --model "$M" --gpu --backend cuda --device 0 \
  --ctx 8320 --kv f16 --threads 6 --chunk 512 --mtp 0 --fixed-experts \
  --pp "$lengths" --tg 128 --reps 5 --json-out target/rs-bench.json

args=(-m "$M" -dev CUDA0 -ngl 99 -t 6 -fa on -ctk f16 -ctv f16 -b 512 -ub 512 -r 5)
"$L/llama-bench" "${args[@]}" -p "$lengths" -n 0 -d 0
"$L/llama-bench" "${args[@]}" -p 0 -n 128 -d "$lengths"
```

Compare prefill at each prompt length and decode at the matching depth. Repeat the longest case
after warmup. The built-in inputs differ, so use the parity check above for output agreement.
For a matched performance test, use identical prompt IDs in both engines and reset the cache between runs.

For MoE models, record the expert counts at startup and check that both engines loaded any required
sidecar weights. To approximate the same number of experts in RAM, add `-ncmoe N` to the llama.cpp
arguments. Start with the number of nonresident experts divided by experts per layer, rounded to the
nearest whole layer. RustingStrata can keep individual experts on the GPU, so the two placements can
still have different hit rates.

## Measure a chat workload

This is the method [BENCHMARKS.md](../results/comparisons.md#adding-an-entry) points at for its own numbers; it is
stated once, here.

Use both engines as servers for latency comparisons. Run the same client against each with the same request body,
chat template, system prompt, thinking setting, output limit and sampling parameters. Check the client's overrides.
For example, compare `--kv q8-q4` with `-ctk q8_0 -ctv q4_0`. Keep MTP off in both for the baseline.
Report a second run with MTP separately.

1. Warm up each server. Run at least three measured requests at each prompt length. Specify the number of input,
   cached and generated tokens. Keep cold prompts and reused prefixes in separate results.
2. Measure time to first generated token from request start. Count reasoning tokens too. For a reply of N tokens,
   decode speed is (N - 1) divided by the seconds from the first to the last token.
3. Report the median and range at each depth. Include the prompt, exact commands, memory settings and whether
   the model fit in RAM. A long prompt with a cold page cache can spend much of its time reading the model.

The `generate` summary and llama.cpp's `timings` describe work inside each engine. Client timings also include
request handling, queueing and transport. Keep these measurements separate.


## Tokenization and scoring

`tokenize` encodes text with the model's GGUF tokenizer and prints `{"tokens": [...]}`:

```bash
rustingstrata tokenize --model model.gguf --input "Hello, world!"
printf '<|im_start|>user\nhi<|im_end|>\n' | rustingstrata tokenize --model model.gguf --input - --parse-special
```

`score` teacher-forces `{"prompt": [ids], "continuation": [ids]}` (`--input -` reads stdin) and prints `{"argmax": [...], "top5": [[id, logprob], ...]}` for each continuation position.

With `--full-logits PATH`, `score` also streams the raw unnormalized logits incrementally to `PATH` (refusing to overwrite or truncate an existing file):

The file is raw `f32` little-endian (`<f4`), no header, `[n_positions, vocab]` row-major, row `i` the
distribution predicting `continuation[i]`, columns in GGUF token-ID order.

```bash
rustingstrata score --model model.gguf --input prompt.json --full-logits logits.bin
python3 - <<'PY'
import json
import numpy as np

with open("prompt.json") as prompt:
    positions = len(json.load(prompt)["continuation"])
logits = np.fromfile("logits.bin", dtype="<f4").reshape(positions, -1)
print(logits.shape)
PY
```

With `--request FILE --logprobs FILE` instead of `--input`, `score` runs many conversations as prompts and writes only the
log-probabilities asked for (NemoChonk only). The files are those of Basalt's quality suite, which compares a model with its
original; [comparisons.md](../results/comparisons.md#quality-vs-the-original-model-nemochonk-nano) has the whole procedure. Both are
little-endian without a header:

- **Request**, all `i32`: the number of conversations. For each one, its token count and tokens, then its row count and the rows.
  A row is a position, the number of token ids and the ids. Position `i` is the distribution after tokens `0..=i`.
- **Output**, for each row in the same order: the log-probability of each id (`f32`), the probability left for all other tokens
  (`f32`) and the most likely token (`i32`). An existing file is not overwritten.

```bash
rustingstrata score --model NemoChonk-Nano.gguf --request req.bin --logprobs test.bin
```
