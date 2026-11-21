#!/usr/bin/env bash
# After an INTENDED behavior change: regenerate the expected outputs of the replay regression fixture
# (tests/expected/replay_regression.json) and show what changed. Review the diff before committing;
# every changed line is a changed result.
set -euo pipefail
cd "$(dirname "$0")/.."

CSE542_UPDATE_EXPECTED=1 python3 -m unittest tests.test_replay_regression
git --no-pager diff --stat -- tests/expected/replay_regression.json
echo "Inspect with: git diff tests/expected/replay_regression.json"
