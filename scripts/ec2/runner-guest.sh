#!/usr/bin/env bash
# Guest runner for one coordinator or worker (started by runner-user-data.sh.in from the verified infra bundle).
# Builds the pinned environment, runs the role under a restart supervisor, uploads logs and powers off
# (instance-initiated shutdown = terminate; the root volume is deleted on termination).
set -uxo pipefail
export HOME="${HOME:-/root}"          # git/pip need it; cloud-init provides none
: "${ROLE:?}" "${STORE:?}" "${RUN_ID:?}" "${MAX_RESTARTS:?}"
BASE=/opt/cse542-runner
LOG=/var/log/cse542-runner.log
NAME=$ROLE${WORKER_ID:+-$WORKER_ID}

finish() {
    status=$?
    trap - EXIT
    set +e
    aws s3 cp "$LOG" "$STORE/logs/guest-$NAME.log" --only-show-errors
    printf '{"role":"%s","worker_id":"%s","exit_status":%s,"at":"%s"}\n' "$ROLE" "${WORKER_ID:-}" "$status" \
        "$(date -u +%Y-%m-%dT%H:%M:%SZ)" > /tmp/guest-exit.json
    aws s3 cp /tmp/guest-exit.json "$STORE/logs/guest-exit-$NAME.json" --only-show-errors
    shutdown -h now "cse542 runner $NAME finished"
    exit "$status"
}
trap finish EXIT

# uv (pinned, from PyPI) only exports the locked pins; the environment itself is a plain venv + pip install.
UV_VERSION=0.13.9
if [[ ! -x $BASE/uv/bin/uv ]]; then
    /usr/bin/python3 -m venv "$BASE/uv" && "$BASE/uv/bin/pip" install -q --disable-pip-version-check "uv==$UV_VERSION" \
        || { echo "FAIL: could not install uv==$UV_VERSION" >&2; exit 71; }
fi
env_json=$(/usr/bin/python3 -m scheduler env --uv-groups aws --uv "$BASE/uv/bin/uv" --repo . \
    --root "$BASE/envs" --base-python /usr/bin/python3)
PY=$(printf '%s\n' "$env_json" | tail -n 1 | /usr/bin/python3 -c 'import json,sys; print(json.load(sys.stdin)["python"])')
[[ -x $PY ]] || { echo "FAIL: no environment python from: $env_json" >&2; exit 70; }
chronyc tracking || true
args=(--store "$STORE" --workdir "$BASE/work" --envs-root "$BASE/envs")
if [[ $ROLE == worker ]]; then
    args+=(--id "$WORKER_ID" --backend systemd)
fi
"$PY" -m scheduler supervise --max-restarts "$MAX_RESTARTS" --delay 10 -- "$ROLE" "${args[@]}"
