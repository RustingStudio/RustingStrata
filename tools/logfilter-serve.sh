#!/bin/bash
# Keep all server logs except the expected per-request client-disconnect lines.
# This wraps the existing binary so production can be fixed without rebuilding the tree.
set -u
exec 3>&1
exec > >(exec grep -vE --line-buffered '^\[[0-9:]+\] request [0-9]+: (Broken pipe|Connection reset by peer|Connection aborted|client closed the connection)( \(os error [0-9]+\))?$' >&3) 2>&1
exec "$@"
