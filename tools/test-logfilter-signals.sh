#!/bin/bash
# A wrapper terminated by a signal must terminate and reap its server child.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
tmp=$(mktemp -d)
cleanup() { rm -rf "$tmp"; }
trap cleanup EXIT

pid_file=$tmp/child.pid
bash "$here/logfilter-serve.sh" bash -c '
    trap "exit 42" TERM
    echo $$ > "$1"
    while :; do sleep 1; done
' _ "$pid_file" >"$tmp/wrapper.out" 2>&1 &
wrapper=$!

for _ in $(seq 1 50); do
    [ -s "$pid_file" ] && break
    sleep 0.1
done
if [ ! -s "$pid_file" ]; then
    echo "FAIL: server child did not start" >&2
    kill -KILL "$wrapper" 2>/dev/null || true
    exit 1
fi
child=$(cat "$pid_file")

# Do not let a regression hang the test suite.
(
    sleep 5
    kill -KILL "$wrapper" "$child" 2>/dev/null || true
) &
watchdog=$!

kill -TERM "$wrapper"
set +e
wait "$wrapper"
status=$?
set -e
kill "$watchdog" 2>/dev/null || true
wait "$watchdog" 2>/dev/null || true

if [ "$status" -ne 42 ]; then
    echo "FAIL: wrapper exit status $status, expected the server's 42" >&2
    kill -KILL "$child" 2>/dev/null || true
    exit 1
fi
if kill -0 "$child" 2>/dev/null; then
    echo "FAIL: server child $child is orphaned" >&2
    kill -KILL "$child" 2>/dev/null || true
    exit 1
fi

echo "PASS: wrapper forwarded SIGTERM and reaped the server child"
