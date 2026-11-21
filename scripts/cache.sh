#!/usr/bin/env bash
# Show the size of the experiment cache (cache/), or delete it.
# Usage: scripts/cache.sh [info|clear]
# Deleting is always safe: the next run recomputes what it needs, with identical results.
set -euo pipefail
cd "$(dirname "$0")/.."

case "${1:-info}" in
    info)  python3 -m pipeline.run_cache ;;
    clear) python3 -m pipeline.run_cache --clear ;;
    *) echo "usage: $0 [info|clear]" >&2; exit 2 ;;
esac
