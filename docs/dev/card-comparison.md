# Comparing two cards for long prompts and long replies

Use separate reports for both workloads. The second calibration replaces the active settings for this model
and device order. The margins below are examples in MiB for GPU 0 and GPU 1 respectively.

```bash
rustingstrata calibrate --model model.gguf --device 0,1 --vram-margin 768,512 --ctx 16384 --kv q8 --pp 512,2048,4096,8192 --tg 32 --out ./long-prompts
rustingstrata calibrate --model model.gguf --device 0,1 --vram-margin 768,512 --ctx 16384 --kv q8 --pp 512 --tg 512 --out ./long-replies
```

Use `bench` to compare explicit splits. For example, repeat this command with `--split 80,20`.
Keep the model, prompt file, thread count, chunk size and draft settings the same in both runs.

```bash
rustingstrata bench --model model.gguf --gpu --device 0,1 --split 75,25 --vram-margin 768,512 --ctx 16384 --kv q8 --chunk 1792 --mtp 0 --threads 4 --fixed-experts --prompt-file prompt.txt --pp 512,2048,4096,8192 --tg 128 --reps 3
```

Record each card's free memory before load, margin, weights and state, prefill buffer, expert count and
pool size separately. Compare prompt and generation rates separately and check output agreement on the same
requests. For QSA, include lengths below and above the gather threshold when context permits.

To compare a Qwen PLE tiling on and off:

1. Keep the split fixed and set `STRATA_EXPERT_MB` to the same conservative integer in both runs.
2. That value is a pool budget per card, applied to each. Choose one that fits the tighter card with
   tiling both off and on.
3. Use a fixed chunk, keep `--fixed-experts` and the explicit margins, and vary only
   `STRATA_PLE_TILE`.
4. Check the loaded counts on both cards and look for retries or cache resizing.
5. If either pool shrinks, lower the budget and repeat both runs. Dynamic chunks size their own pools.
