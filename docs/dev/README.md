# Working on RustingStrata

Start with the task you are doing. The [user guides](../README.md) cover normal operation.

| Task | Read |
|---|---|
| Locate a subsystem | [Source map](internals.md#source-map) |
| Investigate a performance change | [Benchmark method](benchmarking.md) · [Compare engines](compare-engines.md) · [Compare GPUs](card-comparison.md) |
| Reproduce a run | [Measurements and logs](../results/README.md) · [Tuning and debug variables](ENV-VARS.md) |
| Check a specific path | [NemoChonk](nemochonk.md) · [KVBits](kvbits.md) · [DeepSeek multi-GPU](deepseek-multigpu.md) · [Gemma 4 resident plan](gemma4-resident-plan.md) |

## Build and test

```bash
export STRATA_MODEL=path/to/model.gguf
cargo build --release
cargo test --release
python3 -I tools/parity.py "$STRATA_MODEL" --extra=--gpu --tag gpu   # agreement with llama.cpp (needs llama-server once)
```

CI only builds, so run the tests before a pull request.

Set `STRATA_MODEL` to a local GGUF and `STRATA_TEST_BACKENDS=cuda` or
`vulkan` to select a GPU backend. Check the test output for skipped cases.

## Updating the docs

- Keep the first screen of each guide focused on a task. Give a working command,
  prerequisites and limits before discussing advanced settings.
- Put user guides in `docs/` and link them from the [guide index](../README.md).
  Keep debugging flags, implementation details and plans in `docs/dev/`.
  Put measurements, commands and raw logs in `docs/results/`.
- Link to the authoritative table instead of copying it. When moving a page,
  search for its old path in scripts, tests and comments too.
- Stage new pages and run `python3 tools/check_docs.py` from the repository root.
  It checks relative inline links and heading anchors in the README and tracked docs.
- `docs/USAGE.md` also supplies calibration prose and the built-in KVBits prompt.
  Use the same explicit prompt file across revisions for comparable measurements.
