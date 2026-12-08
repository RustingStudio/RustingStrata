source .venv/bin/activate
for mib in 64 128 256 512; do
  echo "=== KV_RESIDENT_MIB=$mib ==="
  ./.venv/bin/python ./tools/prefill_bench.py \
    --lengths 65536,131072,262144 \
    --reps 3 \
    --kv-resident-mib $mib \
    --n 32
  ./.venv/bin/python ./tools/prefill_bench.py \
    --lengths 524288 \
    --reps 1 \
    --kv-resident-mib $mib \
    --n 32
done | tee ~/kv_overnight_sweep.log
