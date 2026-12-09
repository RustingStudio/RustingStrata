#!/bin/bash
# Keep startup/settings/errors and the done/failed summary; drop request starts,
# sampling/prefill/decode progress, and routine client disconnects.
# Run the server as a child so the wrapper waits for grep to flush and preserves its status.
set -uo pipefail
if [ "$#" -eq 0 ]; then
    echo "usage: $0 <server command> [args...]" >&2
    exit 2
fi
"$@" 2>&1 | grep -vE --line-buffered '^\[[0-9:]+\] request [0-9]+: (Broken pipe|Connection reset by peer|Connection aborted|client closed the connection)( \(os error [0-9]+\))?$|^\[[0-9:]+\] (request: (GET|POST|PUT|PATCH|DELETE|OPTIONS|HEAD) |sampling:|prefill: [0-9.]+ tok/s, [0-9]+ tok$|decode: [0-9.]+ tok/s, [0-9]+ tok$)'
statuses=("${PIPESTATUS[@]}")
server_status=${statuses[0]}
grep_status=${statuses[1]}
if [ "$grep_status" -gt 1 ]; then
    exit "$grep_status"
fi
exit "$server_status"
