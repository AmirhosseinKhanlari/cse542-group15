# Cost and runtime (estimates, not authorization)

One `m7i-flex.large` at $0.0958/h, standard 30 GiB gp3 at $0.08/GiB-month (730 h/month), and one public IPv4 at $0.005/h total ~$0.1041/hour. No new NAT gateway, cross-region transport or provisioned extra IOPS. Setup and final upload count against the deadline. At the configured runtime ceilings:

| Profile | Epochs incl. warm-ups | Timebox + grace | EC2 + EBS + IPv4 | Ancillary allowance | Estimated total | Approval ceiling |
|---|---:|---:|---:|---:|---:|---:|
| Smoke | 6 | 40 + 2 min | $0.073 | $0.15 | $0.223 | $1 |
| Full | 96 | 240 + 2 min | $0.420 | $0.15 | $0.570 | $5 |

The allowance covers small S3 request volumes, short retention, collection egress and expiry invocation; it assumes roughly ≤1 GB stored for a month and ≤1 GB downloaded. Actual native runtime is unknown until smoke. A defensible full projection uses smoke's bootstrap time plus measured epoch/build and upload times for both feature widths (batch=1 can cost much more than batching). These are planning ceilings, not predictions that all epochs finish. Scheduler delivery delays, a failed termination, retries with new run IDs or retained resources can cost more. Check real billing and retention separately. Run `scripts/local/mantis-aws-orchestrate.sh --config configs/mantis-aws-smoke.yaml estimate` or use `configs/mantis-aws-ab.yaml` for full.
