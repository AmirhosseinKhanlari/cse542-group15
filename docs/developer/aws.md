# AWS pipeline

Runs the existing experiments unchanged on EC2, from frozen inputs in S3, and measures what each update
strategy costs. Owner: Wenjun. Status: first full run (`all`) on `m7i-flex.large` on 2026-11-22: 4.1 h, about
$0.39 ([results](#first-full-run-2026-11-22)).

For the multi-node Spark cluster (distributed PSI counts, worker-count scaling) see
[Distributed PSI on Spark](aws-spark.md); it reuses the bucket, the instance role and the code bundles.

The AWS layer only wraps the scripts in [`scripts/`](../../scripts/index.md). It never changes what an
experiment computes, so a run on EC2 must give the same results as the same commit and inputs locally
(`scripts/compare.sh` checks this, ignoring timings).

The [Mantis backend runbook](../../experiments/aws-mantis-integration/IMPLEMENTATION-PLAN.md) uses a separate approval-gated launcher, one native AMD64 instance, one-shot AWS-side expiry and checksum-verified per-epoch evidence. Its local rehearsal is not a cloud performance result.

## How a run flows

For Mantis, see the [detached launch and collection commands](../../experiments/aws-mantis-integration/IMPLEMENTATION-PLAN.md#detached-smoke-launch-and-later-collection) and the [verified native smoke result](../../experiments/aws-mantis-integration/VERIFICATION.md#live-smoke-2026-11-29-utc). The expiry roles used for that run are scoped to its run ID.

The [full 96-epoch AWS findings](../../experiments/aws-mantis-integration/FINDINGS.md) give per-cell comparisons, independent oracle checks and integration guidance. Use Ck as the provisional online default; keep Mt selectable for a memory-constrained build or large batch. The observed FS-B worker peak saving (~51 MiB) is much larger than its ready-idle saving (~3 MiB). Validate the combined pipeline under its actual memory cap before assigning that headroom to a forest.

```
your machine                      S3 (s3://cse542-g15)                  EC2 (one instance per job)
--------------------------------  ------------------------------------  -----------------------------------
aws_publish.sh code      ──────▶  code/<branch>.bundle          ──────▶ clone the bundle, pip install
aws_publish.sh inputs vN ──────▶  inputs/vN/SHA256SUMS + files  ──────▶ aws_run.sh: fetch, verify hashes,
                                                                         check_data.sh, test.sh, run JOB,
                                  results/<who>/<job>_<type>_<time>/ ◀── upload run folder (also on failure)
aws s3 sync, compare.sh,  ◀─────                                         power off (user-data runs)
aws_cost.py
```

1. **Freeze inputs** (once per data/model version): `scripts/aws_publish.sh inputs vN PATH...`.
2. **Publish code** (after each commit you want to run): `scripts/aws_publish.sh code`.
3. **Launch** one EC2 instance per job, with [`scripts/aws_user_data.sh`](../../scripts/aws_user_data.sh) as
   user data (unattended), or connect and run `scripts/aws_run.sh JOB` yourself.
4. **Collect**: download the run folder, `scripts/compare.sh` against a local reference, and
   `scripts/aws_cost.py` for the cost table.

Two jobs on two instances run in parallel; nothing needs merging, because every run folder is a complete
snapshot (commit, resolved config, input hashes; see [caching](caching.md)). A run from a published bundle
is a clean checkout, so it also serves as the clean reference run asked for in
[next steps](../plans/next-steps.md).

## Scripts

| Script | Where | What it does |
| --- | --- | --- |
| `aws_publish.sh code` | your machine (AWS CLI) | Bundles the current branch to `code/<branch>.bundle` (latest) and `code/<branch>-<commit>.bundle` (kept). Only committed work goes in. |
| `aws_publish.sh inputs vN PATH...` | your machine (AWS CLI) | Uploads files or folders to `inputs/vN/<repository path>` and writes `SHA256SUMS` last. Refuses an existing `vN`. |
| `aws_user_data.sh` | EC2 user data | Installs Python and the AWS CLI, clones the bundle, runs one job as `ubuntu`, terminates. Hard limit `MAX_HOURS` (default 8). |
| `aws_run.sh JOB [options]` | EC2 instance | Fetches and verifies the inputs, runs `check_data.sh` and `test.sh`, runs the job into `results/aws/<run>/`, writes `cost.md` and `aws_run.json`, uploads the folder to `results/$RUN_BY/<run>/`. |
| `aws_cost.py RUN_DIR --price-per-hour P` | anywhere | Cost table (and optional chart) from step-1 and step-2 summaries. |

Jobs for `aws_run.sh`:

| Job | Runs | Time on m7i-flex.large (2 vCPU) |
| --- | --- | --- |
| `smoke` | inputs, hashes, `check_data.sh`, `test.sh` | ~2 min |
| `all` | `all_update_experiments.sh --cache off`, then `cost_benchmark.sh placeholder` | estimate 3-6 h (30 min on 24 cores) |
| `step2`, `step1`, `checkpoint`, `cost_benchmark`, `detector_baseline`, `feature_sets`, ... | that wrapper in `scripts/`, with any extra options passed on | proportionally |

Any new experiment wrapper in `scripts/` becomes a job automatically if it follows the existing convention
(see the contract). Pass `--cache off` when you want training times to be measured rather than reused.

Environment of `aws_run.sh`: `BUCKET` (required), `INPUTS` (default `inputs/v3`), `RUN_BY` (results
subfolder, default `aws`), `PRICE_PER_HOUR` (needed for instance types not in its price table; also for
spot), `SKIP_TESTS=1`, `SHUTDOWN=1`.

## S3 layout

```
s3://cse542-g15/
├── code/
│   ├── aws-run.bundle                 latest bundle of a branch
│   └── aws-run-6b760e8.bundle         every published commit, kept
├── inputs/
│   └── v3/                            frozen; never overwritten
│       ├── SHA256SUMS                 "<sha256>  <repository path>" per file
│       ├── data-cleaning/output/flows_sorted.parquet
│       ├── results/app_disjoint.joblib
│       ├── results/mixed_replay_20261120_v3_clean/thresholds.json
│       └── results/update_comparison_20261120_final/...   (Step 1 plan, needed by feature_sets)
└── results/
    ├── aws/<job>_<instance>_<UTC time>/   runs from aws_run.sh
    └── <name>/...                         anyone's local runs, e.g. results/kalvin/<run>/
```

`inputs/v3` is the frozen v3 setup: dataset v1 (`a104b8b5…`, the file `splits/app_groups_v3.json` was built
from) and the saved forest (`1a668fc2…`). A new model or dataset goes to `inputs/v4` with its own manifest;
`aws_run.sh` refuses to run if `configs/drift_experiment.yaml` names a data or model path that the manifest
does not list.

## Contract

What the AWS scripts rely on. `tests/test_aws_contract.py` checks each item in the fast suite
(`scripts/test.sh`), so a change that breaks AWS fails locally first. To change an item, update the AWS
scripts and this page in the same change.

1. **Experiment wrappers** in `scripts/*.sh` write their results to `$OUTPUT` when it is set, accept
   extra options after their own arguments, and are committed executable (`100755`; on Windows run
   `git update-index --chmod=+x scripts/<name>.sh`). Checks and tools that are not jobs are listed in
   `NOT_JOBS` in the test and in `aws_run.sh`.
2. **`scripts/check_data.sh`, `test.sh`, `all_update_experiments.sh` and `cost_benchmark.sh`** keep their
   names and arguments.
3. **Inputs** are repository-relative paths in `configs/drift_experiment.yaml` (`inputs.data`,
   `inputs.model`, `inputs.app_groups`); app groups stay in Git. Any other git-ignored file a job reads
   (like the Step 1 run for `feature_sets`) must be in the published inputs.
4. **Summary fields** read by `aws_cost.py`:
   - step 2 (`summary.json` with `runs` and `alarm_minus_scheduled`): `runs[strategy][policy]` with
     `timing.training_seconds`, `updates_performed`, `investigations`, `overall.recall`,
     `overall.benign_flag_rate`; top-level `runtime_seconds` and `peak_rss_bytes`;
   - step 1 (`summary.json` with `strategies`): `strategies[name].updates[i]` with `seconds` and
     `training_rows`; top-level `runtime_seconds`.
5. **Dependencies** install with pip on Ubuntu 24.04 (Python 3.12) from exact pins exported from `uv.lock`
   (core + `lightgbm`; `scripts/lib/uv_pins.sh`, which uses a pinned uv only to export). Before 2026-11-30 this
   step used `requirements-lock.txt` or the lower-bound `requirements.txt` (removed). The Python environment lives
   outside the clone (`~/venv`), so `aws_run.json` reports a clean checkout. Every run saves `pip-freeze.txt`
   next to its results.

Adding an optional parameter (for example a `label_weight` for full retraining) needs no AWS change.

## First-time setup (account owner, AWS console)

Done for `cse542-g15` on 2026-11-21; kept here for a new account.

1. Budgets: a $10 monthly cost budget with an email alert (verify the email).
2. S3: bucket `cse542-g15` in `us-east-2` (Ohio), Block all public access on. Launch instances in the
   same region: same-region transfer between S3 and EC2 is free.
3. IAM role `cse542-ec2` (trusted entity EC2) with an inline policy for this bucket only:

   ```json
   {"Version": "2012-10-17", "Statement": [
     {"Effect": "Allow", "Action": ["s3:ListBucket"], "Resource": "arn:aws:s3:::cse542-g15"},
     {"Effect": "Allow", "Action": ["s3:GetObject", "s3:PutObject"], "Resource": "arn:aws:s3:::cse542-g15/*"}]}
   ```

   Instances get temporary credentials from the role; no keys go on an instance.
4. Teammates who run jobs get an IAM user with an access key for the AWS CLI (`aws configure`, region
   `us-east-2`): full access to this bucket, EC2, and `iam:PassRole` on `cse542-ec2` only. Keys are sent
   privately, never committed, and deleted when the project ends.

## Launching a run

1. EC2 > Launch instance, region **us-east-2**:
   - Ubuntu Server **24.04** LTS, 64-bit (x86). (26.04 ships a newer Python that our pinned wheels may not
     support yet.)
   - Instance type: **m7i-flex.large** on the AWS Free plan (2 vCPU, 8 GiB; step 2 peaks at about
     4.2 GiB). The Free plan refuses larger types such as `c6i.2xlarge`; a paid plan can use them.
     `t3.micro` (1 GiB) and `c7i-flex.large` (4 GiB) are too small.
   - Key pair: none (connect with EC2 Instance Connect in the browser). Storage: **30 GiB gp3**.
   - Advanced details: IAM instance profile **cse542-ec2**, Shutdown behavior **Terminate**.
   - Advanced details > User data: paste `scripts/aws_user_data.sh` and edit `JOB` (and `CODE`/`BRANCH`
     if you published another branch). Leave it empty to work interactively instead.
2. Unattended: nothing more to do. Watch with EC2 Instance Connect and
   `tail -f /var/log/cloud-init-output.log`; the run folder appears under `results/aws/` in S3 and the
   instance terminates itself.
3. Interactive (no user data): connect, then

   ```sh
   sudo apt-get update -y && sudo apt-get install -y python3-venv python3-pip unzip tmux
   curl -sS https://awscli.amazonaws.com/awscli-exe-linux-x86_64.zip -o awscliv2.zip && unzip -q awscliv2.zip && sudo ./aws/install
   aws s3 cp s3://cse542-g15/code/aws-run.bundle repo.bundle && git clone -q -b aws-run repo.bundle cse542-group15 && cd cse542-group15
   python3 -m venv ~/venv && . ~/venv/bin/activate
   . scripts/lib/uv_pins.sh && uv_locked_pins ~/pins.txt --group lightgbm && pip install -q -r ~/pins.txt
   export BUCKET=cse542-g15
   scripts/aws_run.sh smoke
   tmux new -s run      # then: SHUTDOWN=1 scripts/aws_run.sh all   (Ctrl+B, D to detach)
   ```

## Collecting and reporting

```sh
aws s3 sync s3://cse542-g15/results/aws/<run> results/aws/<run>
scripts/compare.sh results/alarm_policy_20261120_final results/aws/<run>/experiments/step2
python3 scripts/aws_cost.py results/aws/<run> --price-per-hour 0.0958 --instance m7i-flex.large \
    --minutes-per-investigation 15 --analyst-per-hour 50 --plot cost.png
```

- **Reproducibility:** `compare.sh` ignores timings, cache use and provenance; a match means the cloud run
  reproduces the local result on a different machine.
- **Cost:** compute cost is training seconds / 3600 × hourly price, the marginal cost of updates on a
  running instance; `aws_run.json` and `cost.md` also give the whole run's instance time. The analyst
  cost per investigation is a **placeholder assumption**; state it next to any total.

## What it costs (on-demand Linux, us-east-2, checked 2026-11-21)

| Item | Price | Typical use | Cost |
| --- | --- | --- | --- |
| EC2 m7i-flex.large | $0.0958/h | `all`: 3-6 h | about $0.30-0.60 |
| EC2 c6i.2xlarge (paid plan only) | $0.34/h | `all`: about 1-1.5 h | about $0.35-0.50 |
| S3 Standard | $0.023 per GB-month; same-region transfer free | about 2-4 GB | under $0.10 per month |
| EBS gp3 root volume, 30 GiB | about $0.08 per GB-month, only while the instance exists | hours | cents |

On the Free plan these are paid from the account's credits; the plan cannot charge beyond them. Training
for one full retrain is under a cent; the real cost of an alarm-triggered policy is its investigations.

## Safety

- Every instance is launched with Shutdown behavior **Terminate**; user-data runs also schedule a hard
  power-off after `MAX_HOURS`. Check EC2 > Instances shows **terminated** and EC2 > Volumes is empty.
- No NAT gateway or Elastic IP is needed; use the default VPC.
- `inputs/vN` is never overwritten (`aws_publish.sh` refuses); results go to new folders.
- The bucket is private; the instance role and teammates' keys reach only this bucket.

## First full run (2026-11-22)

`all` on `m7i-flex.large` (2 vCPU) from bundle `25a6d92` and inputs `v3`: exit status 0, 14,697 s
(about $0.39), peak memory 4.0 GiB. Run folder: `s3://cse542-g15/results/aws/all_m7i-flex.large_20261122_144936/`.

| Step 2 | Local reference (24 cores) | EC2 m7i-flex.large |
| --- | --- | --- |
| Whole run | 521 s | 2,245 s ($0.060) |
| One full retrain | about 22 s | 112-116 s ($0.003) |
| keep, incremental, retune_threshold (both policies); full_retrain scheduled | updates, investigations, recall and benign flag rate | same |
| full_retrain alarm-triggered | 8 updates, 19 investigations, recall 0.703 | 9 updates, 20 investigations, recall 0.702 |

Per batch (`compare.sh` against `*_20261120_final`): every run that only uses the saved forest
(`keep`, `retune_threshold`, and `incremental` with placeholder labels, in steps 1 and 2) matches batch for
batch. Every run that trains new trees differs from its first retrain on: full retraining in all five
experiments (step 2 from batch 14 or 20, step 1 from batch 20, generous labels from batch 5) and incremental
updates with generous labels (from batch 105). The differences are small (step-1 full-retrain recall
0.7000 vs 0.7003, generous 0.7094 vs 0.7097; benign flag rate within 0.0014), except that in step 2 they
change one alarm and so one retrain. The likely cause is the scikit-learn version: the reference used
1.7.2 (the saved forest's version), EC2 installed 1.9.1 because `requirements.txt` was not pinned. The
local finals also ran on uncommitted code before the caching commit, a second possible cause. A rerun with exact
pins separates the two (since 2026-11-30 every environment is pinned by `uv.lock`, scikit-learn 1.7.2). The most expensive
setting, 25 full retrains with generous labels, cost $0.076 of compute; at an assumed 15 analyst minutes
per investigation and $50/h, the 20 investigations of alarm-triggered full retraining cost about $250.
