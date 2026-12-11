#!/usr/bin/env bash
# Compile-only NVRTC cache warm-up for the distinct full-source variants.
# Children call ptx() only: no CUDA device, no Gpu::new(), no model, no service change.
set -euo pipefail

cache_dir="${STRATA_CUBIN_CACHE_DIR:-}"
if [[ -z "$cache_dir" ]]; then
  echo "set STRATA_CUBIN_CACHE_DIR to a writable cubin directory" >&2
  exit 2
fi
workers="${STRATA_WARMUP_WORKERS:-8}"

if [[ "${1:-}" != "--run" ]]; then
  cat <<EOF
usage: STRATA_CUBIN_CACHE_DIR=/path/to/cubins $0 [--run]

Dry run: prints this message and compiles nothing. With --run it warms the
distinct full-source variants into \$STRATA_CUBIN_CACHE_DIR using at most
$workers short-lived child processes (clamped to 1..8). It reports key, arch,
hit/miss and elapsed ms per variant and hard-stops after 30 minutes.

A cold run compiles every variant and can take several minutes; only re-runs
against a warm cache are fast.
EOF
  exit 0
fi

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"
mkdir -p -- "$cache_dir"
export STRATA_CUBIN_CACHE_DIR
export STRATA_WARMUP_WORKERS="$workers"

exec cargo test --locked --lib -- cuda::tests::nvrtc_warmup_full_sources --exact --ignored --nocapture