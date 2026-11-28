# AWS bitmap vs Mantis: local verification and EC2 handoff

`flow_distributed` now serves `Mt` (`mantis-bitmap`, Plain/Tokens) over the existing HST1 protocol. This is the
`experiment/aws-mantis-bitmap-integration` worktree, based on `dc438cd`. No AWS A/B or scaling measurements have
been made here. Earlier EC2 results (874 + 1,018 exact A–D trials) did not include Mt.

| Read this | For |
| --- | --- |
| [Architecture](ARCHITECTURE.md) | Which rows a worker owns, distance and tie semantics, and why the reduction is exact |
| [Verification](VERIFICATION.md) | Tests, measured local evidence and outstanding gates |
| [Implementation and deployment](IMPLEMENTATION-PLAN.md) | Build, freeze, verify, run on assigned hosts, collect, clean up |
| [Benchmark plan](BENCHMARK-PLAN.md) | C vs Mt, matched Ck vs Mt control, historical reference, later strong scaling |
| [Cost estimate](COST-ESTIMATE.md) | Two-host envelope, assumptions and separate scaling budget |
| [Limitations](LIMITATIONS.md) | Unsupported outputs, operating conditions and scope of the evidence |

**Authorization:** the `cse542` profile authenticated in a read-only STS check. The default identity did not.
The [teammate-owned AWS workstream](../../docs/plans/workstreams.md#prompt-wa-aws-follow-ups-teammate-owned-for-the-teammate-to-adapt)
does not authorize this Mantis workload. The host scripts run on assigned machines; they do not provision them.
The AWS owner must approve this extension, the data movement, specific resources and budget before deployment.
