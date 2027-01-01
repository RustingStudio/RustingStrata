# Developer notes

Working material, not user documentation: tuning variables, niche procedures and
status-tracked plans. The user guides are one level up, in `docs/`; the index of every
document is [docs/README.md](../README.md).

- [ENV-VARS.md](ENV-VARS.md): tuning and debug environment variables, the long tail. Behavior-visible variables stay documented where the feature is ([USAGE.md](../USAGE.md), [MODELS.md](../MODELS.md), [HIP.md](../HIP.md#switches)).
- [card-comparison.md](card-comparison.md): comparing two cards for long prompts and long replies.
- [gemma4-resident-plan.md](gemma4-resident-plan.md): how `STRATA_G4_RESIDENT` is built. The switch is in [MODELS.md](../MODELS.md#run-the-whole-model-on-the-card-experimental) and the numbers in [results/gemma4-resident.md](../results/gemma4-resident.md).
- [deepseek-multigpu.md](deepseek-multigpu.md): DeepSeek-V4.1-Flash across several cards. The settings below follow from the code and `tests/deepseek_synthetic.rs`, not from a measured host.
- [benchmarking.md](benchmarking.md): what `bench` measures and what to match when comparing it against another engine.
- [internals.md](internals.md): where the code is, and the engine internals that are not knobs.

## Working on the engine

```bash
cargo build --release
cargo test --release      # GPU tests need the model: STRATA_MODEL=path/to/model.gguf
python -I tools/parity.py $M --extra=--gpu --tag gpu   # agreement with llama.cpp (needs llama-server once)
```

CI only builds, so run the tests before a pull request.

The command line is in `src/main.rs`, the HTTP server in `src/serve.rs`, the CPU reference
forward in `src/model.rs` and the GPU forward in `src/gpu_model.rs`. The GPU backends are
`src/cuda/`, `src/vulkan/` and `src/hip/`. The benchmark harness is `bench/`; `tools/`
holds the fixture generators, the parity and load-test scripts and the per-machine bench
scripts named by the run records in [results/](../results/).

## Not knobs

Things that look like a setting and are not.

- The RAM watchdog (`--watchdog`, or `rusting_strata::memory::enable_ram_guards()` when
  embedding) is opt-in and off by default. It polls available RAM every 500 ms and
  hard-exits the process with status 3 and a `*** RAM WATCHDOG TRIP [...]` line on stderr,
  to stop dirty pages spilling to the pagefile and wearing the SSD. It never trips on
  healthy high utilization, only near the floor or on detected spill, pagefile growth or a
  read storm. `STRATA_RAM_FLOOR_MB` sets the floor (default 2048, clamped 512-16384) and
  takes effect only once armed; there is no kill-switch after that, and a machine already
  below the floor trips after ~2 s by design. `STRATA_WD_READ_STORM=0` leaves only the
  read-storm sub-trips off (scattered-ops, sustained-bandwidth, decode-amplification).
  Windows also runs the working-set governor, which trims toward measured private commit
  plus file room as a soft quota, never below private + 512 MiB; `STRATA_WS_CAP_MB`
  tightens that target, never below private + 2 GiB. Linux is watchdog-only: below-floor
  and swap-pagefile trips work, the process-IO and read-storm counters do not exist there.
  Other platforms do not spawn the watchdog, since available RAM cannot be measured.
  Embedding that bypasses both `run()` and `Engine::runner` is uncovered unless the harness
  arms the guards itself.
- `STRATA_CUBIN_CACHE_DIR` moves **only** the compiled CUDA cubins, for when several runs
  or a service need to share a writable directory. It is not an alias for `XDG_CACHE_HOME`:
  routing profiles, calibration results and the HIP paths stay where that variable (or
  `%LOCALAPPDATA%`, or `~/.cache`) puts them, and an empty value is treated as unset. The
  cache key is unchanged — it hashes the generated source, the target architecture and the
  NVRTC tag (toolkit version plus `STRATA_NVRTC_OPTS`) — so a cubin is reused only for the
  same triple and the NVRTC version and architecture guards still apply. Writes are
  published by rename, so parallel processes cannot read a partial cubin.
- The paged KV copy path (`--kv-stream`): pages move on a side queue so the copy engine
  overlaps compute, and the event wait that retires a page is ordered against the decode
  submission rather than the copy, which is why a pool budget can look idle at the moment a
  page is still in flight. The user-visible contract is [KV_STREAM.md](../KV_STREAM.md).