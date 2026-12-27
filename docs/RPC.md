# Layers on another machine

`--rpc` runs the first layers of a model on the GPU of another machine. The machine you type on runs the rest of the
layers, the output head and sampling. Use it when one card does not hold the model, or holds too few of its experts.

## Setup

Both machines need the same GGUF file and should run the same RustingStrata version. They check when they connect: a
worker with another file or another protocol version is refused. Two versions with the same protocol are not caught.

On the worker machine:

```bash
rustingstrata rpc-worker --model model.gguf --addr 0.0.0.0:50052
```

On the main machine:

```bash
rustingstrata serve --model model.gguf --gpu --rpc 192.168.1.5:50052
```

The load prints the split, such as `layers 0-11 on 192.168.1.5:50052, 12-35 on this machine`.

- Without `--split`, the layers follow the free VRAM of each card. For dense models the last local card's
  share is calculated after subtracting the output head. This estimate excludes KV, scratch and desktop activity.
  If prefill stalls, check shared GPU memory on Windows and move a few layers away from the crowded card. `--split 40,60` sets them by hand: the workers'
  shares first, in `--rpc` order, then the local devices.
- `--rpc a:50052,b:50052` uses several workers, in that order. `--device 0,1` on the main machine works too.
- A worker uses one GPU (`--device N`). It serves one main machine at a time and waits for the next one after it
  leaves.
- Give both machines the same `--kv` and `--llama-numerics`. A worker with other values refuses the load.
- `--fixed-experts`, `--vram-margin`, `--backend` and `--threads` on the worker work as on a normal run.

## Network

- The worker listens on 127.0.0.1:50052 unless `--addr` says otherwise. `--addr 0.0.0.0:50052` takes other machines;
  open the port in the worker's firewall.
- Set the same `STRATA_RPC_KEY=some-secret` on both machines, and the worker takes only a main machine with that key.
  Without it, anyone who can reach the port can use the worker's GPU, and the worker warns when it listens on more
  than 127.0.0.1.
- The connection is not encrypted, and the key goes over it as plain text. Use it on a network you trust, or keep the
  default address and use an SSH tunnel.
- Each token sends one hidden state each way, about 20 KB for a 27B model. A 4k-token prompt sends about 80 MB, so
  prefill over WiFi is slow. Wired Ethernet is better.
- `STRATA_RPC_TIMEOUT` sets how many seconds the main machine waits on a worker. By default it allows 600 seconds
  for each startup reply (GPU initialization and layer loading) and 120 seconds during inference. An explicit
  value applies to both phases. Set it on the main machine.

## What works

Generate, chat and serve with one conversation, greedy and sampled, n-gram drafts, and a local multi-GPU split with it.
MoE models and MTP drafts should work but have not been tested over the network yet.

These are refused with `--rpc`: `--parallel` above 1, images, `--prompt-cache` and slot save/restore,
`--chunk dynamic`, EAGLE3, DFlash and `--draft-model`, models with PLE layers, and the models that do not run on the
main engine (DeepSeek, GLM, Hy4, Inkling 2, Gemma 4 and the others in MODELS.md). `--cache-ram` is set to 0.

## Why the worker does not hold experts for the main machine

A worker could also hold experts that do not fit on the main card. Then every MoE layer waits for one network round
trip per token, dozens of waits per token. Whole layers on the worker cost one round trip per token.
