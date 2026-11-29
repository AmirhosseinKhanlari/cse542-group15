# AWS bitmap vs Mantis: local verification and EC2 handoff

`flow_distributed` now serves `Mt` (`mantis-bitmap`, Plain/Tokens) over the existing HST1 protocol. This is the
`experiment/aws-mantis-bitmap-integration` worktree, based on `dc438cd`. The single-instance full run verified
96/96 epochs. Earlier EC2 results (874 + 1,018 exact A–D trials) did not include Mt.

| Read this | For |
| --- | --- |
| [Full AWS findings](FINDINGS.md) | Primary result: Ck for online singleton queries; Mt for lower build peaks and selected batched cells. Raw position variation, memory trade-offs and pipeline integration gates |
| [Architecture](ARCHITECTURE.md) | Which rows a worker owns, distance and tie semantics, and why the reduction is exact |
| [Verification](VERIFICATION.md) | Tests, measured local evidence and outstanding gates |
| [Implementation and deployment](IMPLEMENTATION-PLAN.md) | Build, freeze, verify, run on one AMD64 instance, collect, clean up |
| [Benchmark plan](BENCHMARK-PLAN.md) | C vs Mt, matched Ck vs Mt control, historical reference, later strong scaling |
| [Cost estimate](COST-ESTIMATE.md) | Single-instance envelopes, assumptions and separate scaling budget |
| [Limitations](LIMITATIONS.md) | Unsupported outputs, operating conditions and scope of the evidence |

**Status:** native single-instance smoke and full runs completed; multi-host scaling and manifest-bound classification replay remain untested. Both launch profiles ship disabled. See the [single-instance runbook](IMPLEMENTATION-PLAN.md) for collection and reproduction.
