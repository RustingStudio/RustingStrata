#!/bin/bash
# Keep startup/settings/errors and the done/failed summary; drop request starts,
# sampling/prefill/decode progress, and routine client disconnects.
# Run the server as a child so the wrapper waits for grep to flush and preserves its status.
set -uo pipefail
"$@" 2>&1 | grep -vE --line-buffered '^\[[0-9:]+\] request [0-9]+: (Broken pipe|Connection reset by peer|Connection aborted|client closed the connection)( \(os error [0-9]+\))?$|^\[[0-9:]+\] (request: (GET|POST|PUT|PATCH|DELETE|OPTIONS|HEAD) |sampling:|prefill:|decode:)'
exit ${PIPESTATUS[0]}
