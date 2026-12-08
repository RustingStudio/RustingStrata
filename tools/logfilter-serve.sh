#!/bin/bash
# Keep startup/settings/errors and one done summary per request; drop client disconnects
# and routine request/sampling/prefill/decode progress lines.
# This wraps the existing binary so production can be fixed without rebuilding the tree.
set -u
exec 3>&1
exec > >(exec grep -vE --line-buffered '^\[[0-9:]+\] request [0-9]+: (Broken pipe|Connection reset by peer|Connection aborted|client closed the connection)( \(os error [0-9]+\))?$|^\[[0-9:]+\] (request:|sampling:|prefill:|decode:)' >&3) 2>&1
exec "$@"
