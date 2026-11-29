# Single-instance runbook

**Both profiles ship with launch disabled.** No cloud verification or cost authorization is implied. Use the same reviewed commit for the controller, published code and executable. The benchmark takes a frozen package (stage manifest, query and shard arrays, independent `oracle.npy`, pinned `package.json`) and a backend selector. The output contract is `epochs/<FS>/k<K>-b<B>/<arm>/<phase>-<rep>/verified.json`. The classification pipeline can consume the chosen selector without changing this service protocol. A throughput result alone does not establish classification quality.

## Review the completed full run

For `mantis-full-20261129T045124Z` the [independent findings](FINDINGS.md) include the condition-by-condition recommendation, runtime and verified teardown. Review does not require another instance. From the original checkout with its launch ledger and the read-capable `cse542` profile:

```bash
PYTHON=results/mantis-dev/venv/bin/python scripts/local/mantis-aws-orchestrate.sh \
  --config configs/mantis-aws-ab.yaml --run-id mantis-full-20261129T045124Z collect
```

Collection creates a fresh local directory, verifies the terminal manifest and raw evidence, then generates `comparison.md` and `comparison.json`. To reproduce aggregation offline, pass that directory to `experiments/aws-mantis-integration/compare.py` with the benchmark Python environment. Published output lives under `s3://cse542-g15/results/rust_aws/mantis-single/mantis-full-20261129T045124Z/output/`; bootstrap/exit evidence is in the sibling `logs/` prefix. For late read-only cleanup checks, query the original instance and volume IDs, not just attached volumes (a detached disk could still cost money):

```bash
aws --profile cse542 --region us-east-2 ec2 describe-instances --filters Name=instance-id,Values=i-0b7329c0182f07a51 --query 'Reservations[].Instances[].State.Name'
aws --profile cse542 --region us-east-2 ec2 describe-volumes --filters Name=volume-id,Values=vol-0cf8a60b395fa8de1 --query 'Volumes[].VolumeId'
```

EC2 eventually removes terminated instances from `describe-instances`; an empty historical lookup is not a timestamp. Use the ledger, terminal marker, guest log and last monitoring samples together. Do not use a delayed `cleanup` invocation's elapsed cost as the lifetime of an already terminated instance.

## Prepare locally (no AWS calls)

Run in Bash from the repository root with Python 3.12, Docker, and a clean checkout. Create **new** output paths. On this Mac the installed QEMU 7 cannot execute the v3 binary; for a local Docker build use a compatible emulator (below) or build on a native AMD64 Linux machine. Never use the emulator on EC2.

```bash
D=experiments/aws-mantis-integration
P=results/aws-mantis-local-TY1vEwgM
R=$(mktemp -d "$PWD/results/mantis-review-XXXXXXXX")
python3 -m venv "$R/env"
source "$R/env/bin/activate"
python -m pip install -r "$D/requirements.txt"
python "$D/smoke_package.py" "$P/aws-pkg-A" "$R/smoke-A"
# Only on this Mac: get the standalone emulator without changing VM binfmt registration.
cid=$(docker create --platform linux/arm64 tonistiigi/binfmt@sha256:400a4873b838d1b89194d982c45e5fb3cda4593fbfd7e08a02e76b03b21166f0)
docker cp "$cid:/usr/bin/qemu-x86_64" "$R/qemu-x86_64"
docker rm "$cid"
MANTIS_LOCAL_BINFMT="$R/qemu-x86_64" bash scripts/ec2/build/build-and-verify.sh "$PWD" "$R/artifact" --local
# Native Linux alternative: bash scripts/ec2/build/build-and-verify.sh "$PWD" "$R/artifact"
SHA=$(python -c 'import json,sys;print(json.load(open(sys.argv[1]))["executable_sha256"])' "$R/artifact/build.json")
A=scripts/local/mantis-aws-orchestrate.sh
SMOKE=(--config configs/mantis-aws-smoke.yaml --package-dir "A=$R/smoke-A")
FULL=(--config configs/mantis-aws-ab.yaml --package-dir "A=$P/aws-pkg-A" --package-dir "B=$P/aws-pkg-B")
PIN=(--build-manifest "$R/artifact/build.json" --expected-binary-sha "$SHA")
"$A" "${SMOKE[@]}" "${PIN[@]}" --skip-aws preflight
"$A" "${FULL[@]}" "${PIN[@]}" --skip-aws preflight
```

Record the reviewed binary hash separately before authorizing either launch. Normal builds do not save the container archive; the executable and build manifest are retained and transferred. No registry push, Docker or compiler on EC2. The two profiles consume identical build settings. Full packages are the existing 447K familiarity fold (22/110 features); smoke slices 16 archived queries and oracle rows, verifying source hashes first. There is no generator for Claude's redesigned workload here; new workloads need independently reviewed package pins and a new run.

## Owner prerequisites

- Confirm workload rights, budget, retention, actual region prices, invitation to use this account, AMI/subnet/AZ, two vCPUs, 8 GiB host, gp3 storage, S3 connectivity and access to apt/PyPI. No inbound connection is required. Confirm the configured **existing** instance profile name; guest needs scoped S3 read for its inputs and write for its output/logs. No EC2 terminate permission on the guest.
- The controller needs scoped EC2 launch/describe/tag/terminate, S3 list/get/put, STS identity, Lambda get-configuration, Scheduler create/get with auto-delete, and pass-role for the existing EC2 and scheduler roles. The launcher does not create IAM, networks, Lambda functions or buckets.
- An **already installed** versioned AWS Lambda running `deadline_lambda.handler` and an existing Scheduler invocation role are required. To prepare the exact ZIP locally: `python scripts/ec2/deadline_lambda.py "$R/expiry.zip"`. Owner installs/verifies the function and publishes an immutable version separately. Scheduler's role must allow invocation of that version; the Lambda role needs DescribeInstances and TerminateInstances restricted to the project's tagged resources. Verify async retries and failure monitoring with the owner. Export `MANTIS_EXPIRY_LAMBDA` (numeric-version ARN) and `MANTIS_SCHEDULER_ROLE` (role ARN). Its region and account must match the caller. Prelaunch checks the published ZIP hash and handler and confirms the one-shot schedule before sending RunInstances. A process on the Mac cannot substitute for this check.
- The schedule targets the run's client token, project and run ID, including after a lost launch response. It survives client shutdown; it auto-deletes after delivery. The guest also installs a persistent absolute poweroff timer **before** network setup (instance-initiated shutdown terminates); the detached local watchdog is supplementary. AWS delivery, IAM, clock or control-plane failures are still possible. Scheduler operates at minute granularity. No timer is a billing hard cap.

## Commands after independent review and explicit authorization only

### Detached smoke launch and later collection

From the repository root, after the owner provides both ARNs above, set `ID` to a new run ID and `SMOKE_CONFIG` to the approved smoke YAML. Keep `ID` and the local `results/aws-mantis-single-$ID/` ledger. For the prepared Mac checkout (`results/mantis-dev`), the two independent commands are:

```bash
PYTHON=results/mantis-dev/venv/bin/python scripts/local/mantis-aws-orchestrate.sh --profile cse542 --run-id "$ID" --config "$SMOKE_CONFIG" --package-dir A=results/mantis-dev/smoke-A --build-manifest results/mantis-dev/smoke-ready-build/build.json --expected-binary-sha 7f8b0b96ea282dbfd40bc83506d22496bdcc01f7a7745296be03f7e23859ef30 launch --authorized-run-id "$ID" --no-wait
PYTHON=results/mantis-dev/venv/bin/python scripts/local/mantis-aws-orchestrate.sh --config configs/mantis-aws-smoke.yaml --run-id "$ID" collect
```

Collection uses the profile, S3 URI and pins saved at launch. Wait for the launch command to report the running instance before disconnecting. EC2 user data owns execution; the Mac is not in the upload or shutdown path. The guest checkpoints each verified epoch, publishes checksums and a terminal marker before normal shutdown, and attempts a final log upload. A hard deadline or outage can interrupt publication: collection then reports incomplete evidence. Use `status` and the cleanup command below to check termination and volume removal. `benchmark.backends` can select any nonempty subset of C, Ck and Mt; the default includes all three.

### Other approved runs

Use an approved **copy** of the appropriate config with only `run.launch_enabled: true` changed. Keep the committed files disabled. Replace the config argument in the arrays above for the authorized profile, e.g. `SMOKE[1]="$R/approved-smoke.yaml"`. The owner must supply the approved copy, credentials, role ARNs and reviewed SHA. Specify the same profile/config and run ID throughout. Neither estimate nor preflight grants authorization.

```bash
export AWS_PROFILE=cse542
S=mantis-smoke-$(date -u +%Y%m%dT%H%M%SZ)
"$A" "${SMOKE[@]}" "${PIN[@]}" --run-id "$S" dry-run
"$A" "${SMOKE[@]}" "${PIN[@]}" --run-id "$S" launch --authorized-run-id "$S"
# Only after checking smoke's oracle, report, cleanup.json and cloud expiry, with NEW full approval:
F=mantis-full-$(date -u +%Y%m%dT%H%M%SZ)
"$A" "${FULL[@]}" "${PIN[@]}" --run-id "$F" dry-run
"$A" "${FULL[@]}" "${PIN[@]}" --run-id "$F" launch --authorized-run-id "$F"
```

The orchestrator reserves a unique S3 prefix, uploads a shallow code snapshot, packages and binary, arms expiry, issues **one** launch, and reconciles ambiguous responses without retrying RunInstances. Each verified epoch is uploaded; the hash of `SHA256SUMS` is published in `output/terminal.json` only after the final sync. The normal launch waits, confirms termination and volume removal, downloads into a new directory, verifies hashes and runs the comparator. For recovery use the original local ledger (archive it); never issue another launch to discover a lost instance.

```bash
ID=$S                         # or $F for full
CFG=${SMOKE[1]}               # or ${FULL[1]}
"$A" --config "$CFG" --run-id "$ID" status
"$A" --config "$CFG" --run-id "$ID" collect --allow-incomplete
"$A" --config "$CFG" --run-id "$ID" cleanup
# To re-aggregate: use the exact directory printed by collect:
python "$D/compare.py" "$COLLECTED_DIR"
```

`results/aws-mantis-single-$ID` holds controller records. Incomplete collection retains available raw evidence; missing terminal publication is an error, not a partial performance result. Bootstrap/guest failures and final guest log, if uploaded, reside alongside `output/` under the ledger's `s3_uri`. Check for persistent volumes and unexpected charges after teardown; do not delete shared resources. Retention of S3 evidence is owner-managed.
