# The clean-GPU A/B for --kv-resident-mib-decode: prefill-only vs +decode budget, at the long
# contexts, with the VRAM accounting lines (kv MB, resident experts, chunk halving) printed per run.
# Run it in a clean-GPU window (Ember/Ollama unloaded) for a definitive verdict; the contaminated
# first run (2026-12-08, Ember loaded) showed 1024 MB losing on both prefill and decode, but Ember
# on the card skews exactly the expert cache + vram_short chunk-halving that dominated it.
source .venv/bin/activate
for cfg in "256" "256 1024" "256 512"; do
  echo "=== prefill ${cfg%% *} MiB$([ "$cfg" = "256" ] || echo " + decode $(echo $cfg | cut -d' ' -f2) MiB") ==="
  if [ "$cfg" = "256" ]; then
    ./.venv/bin/python ./tools/prefill_bench.py --lengths 131072,262144 --kv-resident-mib 256 --n 128
  else
    ./.venv/bin/python ./tools/prefill_bench.py --lengths 131072,262144 --kv-resident-mib 256 --kv-resident-mib-decode $(echo $cfg | cut -d' ' -f2) --n 128
  fi
done | tee ~/kv_decode_ab.log
