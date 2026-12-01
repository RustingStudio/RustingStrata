#!/usr/bin/env bash
set -uo pipefail
source <(sed -n '/^D=/,/^log "series start"/p' /tmp/claude/strata-compare/run-series.sh | sed '$d')
cpuidle() { local l; l=$(cut -d' ' -f1 /proc/loadavg); log "load $l"; awk -v l=$l 'BEGIN{exit !(l<3)}' || { log "CPU busy, stopping"; exit 1; }; }
log "clean rerun start"
cpuidle; run_strata ud-iq4_xs-nodraft-128k clean-strata-nodraft
cpuidle; precheck
svc start cmp-rusting -l "$D/clean-rusting-server.log" -- "$RS" serve --model "$M" --gpu --backend hip \
  --ctx 131072 --kv q8 --mtp 0 --vram-margin 2048 --think false --addr 127.0.0.1:8083 --usage-log $D/clean-rusting-usage.jsonl || exit 1
if wait_up 8083 cmp-rusting; then STRATA_HARNESS_OUT="$D/out" python3 "$D/harness.py" 8083 clean-rusting $SIZES || log "harness failed"; fi
stop cmp-rusting
log "clean rerun done"
