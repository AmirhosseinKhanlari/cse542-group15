#!/usr/bin/env bash
# Locked dependency pins for EC2 guests and other hosts without uv (source this file from the repository root).
#   uv_locked_pins OUT_FILE [uv export arguments, e.g. --group spark | --only-group retrieval-harness]
# Writes exact name==version pins from uv.lock (core dependencies unless --only-group); install them with
# `pip install -r OUT_FILE` (pip evaluates any environment markers). uv itself is a pinned PyPI wheel in a
# throwaway venv; it only exports, the environment remains a plain venv + pip install.
UV_VERSION=${UV_VERSION:-0.13.9}
uv_locked_pins() {
    local out=$1; shift
    local uv=${UV_BIN:-}
    if [[ -z $uv ]]; then
        if command -v uv >/dev/null 2>&1; then uv=$(command -v uv)
        else
            local venv=${UV_VENV:-/tmp/uv-$UV_VERSION}
            [[ -x $venv/bin/uv ]] || { python3 -m venv "$venv" && "$venv/bin/pip" install -q --disable-pip-version-check "uv==$UV_VERSION"; } || return 1
            uv=$venv/bin/uv
        fi
    fi
    "$uv" export --frozen --no-hashes --no-header --no-annotate --no-emit-project "$@" > "$out"
}
