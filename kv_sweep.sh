#!/bin/sh
# The overnight resident-budget sweep behind docs/KV_STREAM.md: the paged pool at 64 / 128 / 256 / 512 MiB
# resident, short and very long contexts.
#
#   MODEL and FILLER are required (machine-specific); OUT names where the log lands.
#
#   MODEL=~/models/model.gguf FILLER=~/books/sample.txt OUT=/tmp/kv_sweep.log sh kv_sweep.sh
#
# Run it from the repo root; needs tools/prefill_bench.py's dependencies (tiktoken).
set -eu

: "${MODEL:?set MODEL to the model GGUF to sweep}"
: "${FILLER:?set FILLER to a large varied text (the clutter pool)}"
OUT="${OUT:-kv_sweep.log}"

for mib in 64 128 256 512; do
  echo "=== KV_RESIDENT_MIB=$mib ==="
  python3 ./tools/prefill_bench.py \
    --model "$MODEL" --filler "$FILLER" \
    --lengths 65536,131072,262144 \
    --reps 3 \
    --kv-resident-mib "$mib" \
    --n 32
  python3 ./tools/prefill_bench.py \
    --model "$MODEL" --filler "$FILLER" \
    --lengths 524288 \
    --reps 1 \
    --kv-resident-mib "$mib" \
    --n 32
done | tee "$OUT"
