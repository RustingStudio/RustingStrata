#!/bin/sh
# The RX 9070 XT HIP-vs-Vulkan A/B sweep behind docs/KV_STREAM.md's tables: every MTP depth x resident
# budget x decode budget x backend, one prefill_bench run each.
#
#   MODEL names the model GGUF (required); PLE names its per-layer n-gram table (pass PLE= for a
#   model without one); OUT names where the sweep's log lands.
#
#   MODEL=~/models/model-00001-of-00002.gguf PLE=~/models/ngram.gguf OUT=/tmp/kv_ab.log sh tools/kv_hip_ab.sh
#
# Run it from the repo root; it needs tools/prefill_bench.py's dependencies (tiktoken).
set -eu

: "${MODEL:?set MODEL to the model GGUF to sweep}"
PLE="${PLE-}"
OUT="${OUT:-kv_ab.log}"
# An empty PLE omits the flag entirely (prefill_bench.py passes --ple through only when set); ${PLE:?} would
# abort on the empty value too, making the documented "pass PLE= to omit it" impossible.
if [ -n "$PLE" ]; then set -- --ple "$PLE"; else set --; fi

for mpred in 0 1 2 4; do
  for resident in 256 450 512; do
    for decode in 512 1024 1350 1536; do
      for be in hip vulkan; do
        echo "=== backend=$be mtp=${mpred} resident=${resident}MiB decode=${decode}MiB ==="
        python3 ./tools/prefill_bench.py \
          --model "$MODEL" "$@" \
          --mtp "$mpred" \
          --lengths 16384,65536,131072 \
          --kv-resident-mib "$resident" \
          --kv-resident-mib-decode "$decode" \
          --backend "$be" \
          --n 128
      done
    done
  done
done | tee "$OUT"
