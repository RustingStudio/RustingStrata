# Compare RustingStrata and llama.cpp

Use the same machine and GGUF revision, including the same Engram or PLE file when the model uses one.
Run one engine at a time. Close other GPU workloads and record the driver, backend, engine revisions and free VRAM.
For a split model, record the layer split and CPU expert placement in both engines.

## Check the raw prompt

These Bash commands use a small Qwen GGUF that fits on one GPU. Start with one slot, greedy decoding,
no draft or MTP, and f16 for both K and V. Set `M` to your file. Use a longer prompt for a speed test.

```bash
M="$HOME/models/Qwen3-0.6B-Q8_0.gguf"
P='The capital of France is'
rustingstrata generate --model "$M" --gpu --backend vulkan --device 0 \
  --ctx 8192 --kv f16 --threads 6 --chunk 512 --mtp 0 --fixed-experts \
  --temp 0 --repeat-penalty 1 --prompt "$P" -n 128
```

Once that process exits, start a Vulkan build of llama.cpp on the same GPU. Check the device in the startup log.
For models larger than VRAM, tune offload for each engine and include both commands with the result.

```bash
llama-server -m "$M" --host 127.0.0.1 --port 18236 -np 1 -c 8192 \
  -t 6 -ngl 99 -b 512 -ub 512 -ctk f16 -ctv f16
```

In another terminal, send the same text without a chat template. This example uses `jq` and `curl`.

```bash
P='The capital of France is'
jq -n --arg p "$P" '{prompt:$p,n_predict:128,temperature:0,repeat_penalty:1,cache_prompt:false}' |
  curl -fsS http://127.0.0.1:18236/completion -H 'Content-Type: application/json' --data-binary @- |
  jq '{content,tokens_evaluated,tokens_predicted,timings}'
```

Compare the token counts first. A leading BOS token or a trailing newline can change them. An early EOS can
shorten the reply. If outputs diverge, compare the first differing token before drawing conclusions about speed.
For a token-by-token check on supported models, see [the parity tool](../tools/parity.py).

## Measure a chat workload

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
