#!/usr/bin/env bash
# Publish what an EC2 run needs to S3 (needs the AWS CLI with write access to the bucket).
#
# Usage: BUCKET=cse542-g15 scripts/aws_publish.sh code
#          Bundle the current branch and upload it as code/<branch>.bundle (latest) and
#          code/<branch>-<commit>.bundle (kept). Only committed work is included.
#        BUCKET=cse542-g15 scripts/aws_publish.sh inputs vN PATH...
#          Upload frozen input files (or folders) under inputs/vN/<repository path>, with a SHA256SUMS
#          manifest that scripts/aws_run.sh verifies. Refuses an existing vN: frozen inputs never change.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${BUCKET:?set BUCKET, e.g. BUCKET=cse542-g15}"

case "${1:-}" in
    code)
        branch=$(git rev-parse --abbrev-ref HEAD)
        commit=$(git rev-parse --short HEAD)
        if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
            echo "warning: uncommitted changes are not in the bundle" >&2
        fi
        tmp=$(mktemp -d)
        git bundle create "$tmp/repo.bundle" HEAD "$branch"
        aws s3 cp "$tmp/repo.bundle" "s3://$BUCKET/code/$branch-$commit.bundle" --only-show-errors
        aws s3 cp "$tmp/repo.bundle" "s3://$BUCKET/code/$branch.bundle" --only-show-errors
        rm -r "$tmp"
        echo "Published s3://$BUCKET/code/$branch.bundle ($commit); clone with: git clone -b $branch <bundle>"
        ;;
    inputs)
        version=${2:?usage: $0 inputs vN PATH...}
        shift 2
        [ $# -gt 0 ] || { echo "usage: $0 inputs vN PATH..." >&2; exit 2; }
        if aws s3 ls "s3://$BUCKET/inputs/$version/SHA256SUMS" >/dev/null 2>&1; then
            echo "s3://$BUCKET/inputs/$version already exists; frozen inputs are never overwritten" >&2
            exit 1
        fi
        tmp=$(mktemp -d)
        find "$@" -type f | sort | xargs sha256sum > "$tmp/SHA256SUMS"
        cat "$tmp/SHA256SUMS"
        while read -r sum path; do
            aws s3 cp "$path" "s3://$BUCKET/inputs/$version/$path" --only-show-errors
        done < "$tmp/SHA256SUMS"
        # The manifest goes last, so a half-finished upload is never mistaken for a complete version.
        aws s3 cp "$tmp/SHA256SUMS" "s3://$BUCKET/inputs/$version/SHA256SUMS" --only-show-errors
        rm -r "$tmp"
        echo "Published s3://$BUCKET/inputs/$version; run with INPUTS=inputs/$version"
        ;;
    *)
        echo "usage: $0 code | inputs vN PATH..." >&2
        exit 2 ;;
esac
