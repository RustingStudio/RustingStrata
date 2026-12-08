# The clean-GPU A/B for the HIP paged-KV path: --kv-stream at 16K/64K on hip vs vulkan, same
# budgets (256 MiB prefill / 512 MiB decode resident), q8 KV, 128 generated tokens per run so the
# decode rates and the per-run VRAM accounting lines land in the log. Run it in a clean-GPU window
# (serve stopped, Ember/Ollama unloaded): the paged pool sizes off free VRAM, and a contaminated
# window skews the expert cache and the vram_short chunk halving, not the backend.
# GPU_MAX_HW_QUEUES=2 gives HIP its second (copy) queue, which the paged stream-ins ride.
source .venv/bin/activate
export GPU_MAX_HW_QUEUES=2
for be in hip vulkan; do
  echo "=== backend $be ==="
  ./.venv/bin/python ./tools/prefill_bench.py \
    --lengths 16384,65536 \
    --kv-resident-mib 256 \
    --kv-resident-mib-decode 512 \
    --backend "$be" \
    --n 128
done | tee ~/kv_hip_ab.log