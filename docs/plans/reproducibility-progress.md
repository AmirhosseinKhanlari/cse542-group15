# Release candidate v2: progress log (durable; read first when resuming)

Branch `final-candidate-v2`, created 2026-11-30 07:45 UTC from `origin/main` **`22f430d`** (tag
`report-ready-20261130`, the report-ready baseline; `main` stays unchanged until final acceptance).

Scope (owner plan, 2026-11-30): uv migration → README → AWS reproduction run-002 and run-003 → three-way comparison
→ merge only if every acceptance criterion passes. Constraints: cumulative AWS spend ≤ $35 (≈ $2.42 used by the
original campaign); deadline Mon 2026-11-30 20:00 EST; never modify `final-evaluation/v1` or `v2`; no new algorithms
or experiment arms; no force-push.

| Time (UTC) | Phase | Event | Commit / run id |
|---|---|---|---|
| 07:45 | 1 | report-ready `main` pushed and tagged (`report-ready-20261130`) | `22f430d` |
| 07:45 | 2 | candidate branch created | `final-candidate-v2` @ `22f430d` |

## Resume

1. `git checkout final-candidate-v2 && git pull --ff-only`, then read this log bottom-up.
2. Active AWS runs, if any, are listed above with their run ids. Status:
   `configs/final-experiments/tools/resume_final.sh status`-style commands are in the campaign section below.
3. Never relaunch a run id listed here; never write to `results/final-evaluation/`.
