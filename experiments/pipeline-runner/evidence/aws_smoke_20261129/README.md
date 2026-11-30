# First EC2 scheduler smoke (owner-approved, $1 ceiling), 2026-11-29/30

Three launches of `configs/runner/smoke-plan.yaml` (t3.small coordinator + 1 × m7i-flex.large worker, us-east-2a),
each with its own run-scoped security group (no inbound rules, default egress), run-scoped expiry roles and Lambda.
Raw S3 copies: `s3://cse542-g15/results/pipeline_runner/<run id>/`. Small files only are kept here.

| Run | Commit | Outcome | Cause / fix |
| --- | --- | --- | --- |
| `runner-smoke-202611292254` | `da1f550` | bootstrap failed closed (exit 128) in 3.5 min; both instances powered off | cloud-init has no `HOME`: `git config --global` failed. Fixed in `9b879f6` (user data exports `HOME=/root`) |
| `runner-smoke-202611292303` | `9b879f6` | guest failed closed (exit 127) after building the pinned environment | `scheduler env` printed a progress line before its JSON on stdout. Fixed in `2e6d0d6` (progress to stderr; guest parses the last line) |
| `runner-smoke-202611300102` | `212ed44` | **ran end to end** in ~5 min: 8 verified, 2 refused (B1k, `retrieval_calibration`), B3 → B2r dependency met, injected coordinator crash after 2 jobs → incarnation 2 resumed in 11 s and finished; `collect --full` verified every manifest | 1 unmet expectation: the OOM probe (B0, 256 MiB) peaked at 234.9 MiB under an enforced `memory.max` of 256 MiB and completed. Not a scheduler fault; probe lowered to 160 MiB |

EC2 facts established by run 3: systemd backend with exact `memory.max` (3 GiB jobs, 256 MiB probe) and `cpu.max`
100%, cgroup peaks per job (235–260 MiB for 10K cells), instance-profile S3 access, environment build, coordinator
restart, queue-drain shutdown, instance-initiated termination. **Not established on EC2:** an OOM kill classified
`oom` (verified only in the systemd 255 VM), cloud-expiry delivery (the guest exits first), multi-node gangs.

Cleanup (each run, `cleanup-verification.txt`): instances terminated, no volumes, schedules absent, Lambda and both
roles deleted, run-scoped security group deleted. After run 3: no instance, volume, schedule, runner Lambda or
run-scoped security group remains under the project tag. Spend: three runs of 3.5, 2 and ~6 minutes on two small
instances (a few cents in total).
