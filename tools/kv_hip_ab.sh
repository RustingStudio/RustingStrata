source .venv/bin/activate
export GPU_MAX_HW_QUEUES=2
MODEL="/home/growlith/.local/share/rusting_strata/models/Qwen4-35B-A3B-GSQ-RCO-IQ3_S/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
PLE="/home/growlith/.local/share/rusting_strata/models/Qwen4-35B-A3B-GSQ-RCO-IQ3_S/Qwen4-35B-A3B-ngram-BF16.gguf"
for mpred in 1 3 4; do
  for resident in 450 512; do
    for decode in 1024 1350; do
      for be in hip vulkan; do
        echo "=== backend=$be mtp=${mpred} resident=${resident}MiB decode=${decode}MiB ==="
        ./.venv/bin/python ./tools/prefill_bench.py \
          --model "$MODEL" \
          --ple "$PLE" \
          --mtp $mpred \
          --lengths 16384,65536 \
          --kv-resident-mib "$resident" \
          --kv-resident-mib-decode "$decode" \
          --backend "$be" \
          --n 128
      done
    done
  done
done | tee ~/kv_hip_ab_iq3xxs_no_max_mtp4.log
