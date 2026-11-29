"""Strict scheduler verify step for one retrieval scalability job (fails closed; no change to the harness).

    python configs/final-experiments/tools/verify_retrieval_cell.py RUN_DIR --arms ck,ck-stream,packed,plain,rrr [--capped]

Writes RUN_DIR/summary.json with the harness's own `scalability.summarize` (the inventory's verify step) and then
requires, beyond it (`summarize` exits 0 whenever the records parse):

* `environment.json`, `work-counters.json` and one `<arm>/record.json` per requested arm;
* no arm with `exactness.exact == false` (the `cell` step already exits 3 for that; checked again here);
* uncapped jobs (R1/R2, R4, R7): every arm answered and is exact;
* capped jobs (R3, `--capped`): every arm is exact, or it has no answer **only** because a phase was killed
  (`killed (SIGKILL: OOM or cap)`) or timed out: the recorded feasibility outcome that R3 measures. Any other
  failure (`exit N`, a harness error) fails verification.

Exit 0 iff all hold; otherwise 1 with the reasons on stderr.
"""
import argparse
import json
import sys
from pathlib import Path

HARNESS = Path(__file__).resolve().parents[3] / 'experiments' / 'cesnet-tls22' / 'shared'
RECORDED_OUTCOMES = ('killed', 'timeout')


def problems(run_dir, arms, capped):
    out = []
    for name in ('environment.json', 'work-counters.json'):
        if not (run_dir / name).is_file():
            out.append(f'missing {name}')
    for arm in arms:
        path = run_dir / arm / 'record.json'
        if not path.is_file():
            out.append(f'{arm}: missing record.json')
            continue
        rec = json.loads(path.read_text())
        exact = (rec.get('exactness') or {}).get('exact')
        statuses = {k: v.get('status') for k, v in (rec.get('phases') or {}).items()}
        if exact is True:
            continue
        if exact is False:
            out.append(f'{arm}: inexact ({rec["exactness"].get("reason")})')
        elif not capped:
            out.append(f'{arm}: no answer in an uncapped job ({statuses})')
        elif not any(str(s).startswith(RECORDED_OUTCOMES) for s in statuses.values()) or any(
                s != 'ok' and not str(s).startswith(RECORDED_OUTCOMES) for s in statuses.values()):
            out.append(f'{arm}: no answer and not a recorded kill/timeout ({statuses})')
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('run_dir', type=Path)
    parser.add_argument('--arms', required=True)
    parser.add_argument('--capped', action='store_true')
    a = parser.parse_args(argv)
    sys.path.insert(0, str(HARNESS))
    from scalability import summarize
    rows = summarize([a.run_dir])
    (a.run_dir / 'summary.json').write_text(json.dumps(rows, indent=1) + '\n')
    found = problems(a.run_dir, [x for x in a.arms.split(',') if x], a.capped)
    for line in found:
        print(f'verify: {line}', file=sys.stderr)
    print(json.dumps({'run_dir': str(a.run_dir), 'arms': a.arms, 'capped': a.capped, 'records': len(rows),
                      'verified': not found}))
    return 1 if found else 0


if __name__ == '__main__':
    sys.exit(main())
