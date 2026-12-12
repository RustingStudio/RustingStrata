#!/bin/bash
# Keep startup/settings/errors and the done/failed summary; drop request starts,
# sampling/prefill/decode progress, and routine client disconnects.
# Run the server as a child so the wrapper can forward signals to it and preserve its status.
set -uo pipefail
if [ "$#" -eq 0 ]; then
    echo "usage: $0 <server command> [args...]" >&2
    exit 2
fi

tmp=$(mktemp -d) || exit 1
fifo=$tmp/output
mkfifo "$fifo" || { rm -rf "$tmp"; exit 1; }
cleanup() { rm -rf "$tmp"; }
trap cleanup EXIT

"$@" >"$fifo" 2>&1 &
server=$!
forward() { kill -"$1" "$server" 2>/dev/null || true; }
trap 'forward TERM' TERM
trap 'forward INT' INT
trap 'forward HUP' HUP

grep -vE --line-buffered '^\[[0-9:]+\] request [0-9]+: (Broken pipe|Connection reset by peer|Connection aborted|client closed the connection)( \(os error [0-9]+\))?$|^\[[0-9:]+\] (request: (GET|POST|PUT|PATCH|DELETE|OPTIONS|HEAD) |sampling:|prefill: [0-9.]+ tok/s, [0-9]+ tok$|decode: [0-9.]+ tok/s, [0-9]+ tok$)' <"$fifo" &
grep_pid=$!

wait "$server"
server_status=$?
wait "$grep_pid"
grep_status=$?
# A signal trap can interrupt the first wait with 128+N before the child is reaped.
wait "$server" 2>/dev/null
reaped_status=$?
if [ "$reaped_status" -ne 127 ]; then
    server_status=$reaped_status
fi
trap - EXIT TERM INT HUP
cleanup
if [ "$grep_status" -gt 1 ]; then
    exit "$grep_status"
fi
exit "$server_status"
