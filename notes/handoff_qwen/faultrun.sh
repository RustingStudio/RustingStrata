#!/usr/bin/env bash
# faultrun.sh NAME [ENV=VAL...] : run the c4k bench and sample faults / disk reads every 2 s
EXTRA=${EXTRA:---chunk 4096}; D=/tmp/claude/strata-compare; name=$1; shift
M=/home/hannes/models/UD-IQ4_XS-v3.1/Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00004.gguf
env "$@" /home/hannes/git_extern/RustingStrata/target/release/rustingstrata bench --model $M --gpu --backend hip \
  ${PPTG:---pp 32768 --tg 64} --reps 1 ${CTX:---ctx 131072} --kv q8 --mtp 0 --vram-margin 2048 $EXTRA > $D/fr-$name.log 2>&1 &
pid=$!
echo "t minflt majflt read_MB cached_GB" > $D/fr-$name.faults
t=0
while kill -0 $pid 2>/dev/null; do
  s=($(cut -d' ' -f10,12 /proc/$pid/stat 2>/dev/null)); r=$(awk '/^read_bytes/{print int($2/1048576)}' /proc/$pid/io 2>/dev/null)
  c=$(awk '/^Cached:/{print int($2/1048576)}' /proc/meminfo)
  echo "$t ${s[0]} ${s[1]} $r $c" >> $D/fr-$name.faults; sleep 2; t=$((t+2))
done
wait $pid; echo "exit $?" >> $D/fr-$name.log
