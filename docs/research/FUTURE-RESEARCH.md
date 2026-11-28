# Future research opportunities

Priorities below are proposals and open experiments; none should be described as implemented results. The order follows the current evidence gap and integration risk.

## Priority 1 — E-A1: fair fixed-memory representation comparison

Compare 4-bit packed rows, plain bitmaps and class-grouped RRR on CESNET 1M FS-A and FS-B using **equivalent streaming loaders** (no arm retains a decoded input matrix), identical queries/oracle, and the same cgroup budgets spanning each arm’s resident size. Record wall time, VmHWM, RssAnon/RssFile, page faults and exactness. This is the most important unresolved comparison: earlier RRR gains confound compression with loader behavior, and packed rows did not use an equivalent streaming loader. Freeze the M4-M1 file format during this benchmark.

## Priority 2 — Distributed RRR integration

Only after local correctness and the E-A1 decision, add an RRR-backed worker option to the current TCP shard protocol. Require byte-identical binary checks across hosts, independent shard/oracle parity, exact coordinator merges, heap/mmap behavior, per-worker memory, build/load costs and direct-vs-TCP timing. Keep existing A–D arms as baselines. Do not imply this exists today.

## Priority 3 — Profile RRR decode, then optimize conditionally

Measure decode share by batch size and layout; distinguish decode, token/class selection, posting accumulation, query scratch and I/O. Optimize only if profiling identifies a dominant decode cost and preserve the on-disk format unless a separate compatibility plan is approved. Compressed retrieval is currently tens to over a hundred times slower in the tested setup, but “decode dominates” remains a hypothesis rather than a measured profile result.

## Priority 4 — PSI plus historical similarity for offline pre-validation

A bounded experiment could ask whether a historical-similarity score helps rank candidates or windows before expensive validation, while keeping labels, packages, time order and detector outputs isolated. First specify the query/reference identity, temporal availability, decision metric and baseline. This is **not** a current PSI or validation-gate component. Do not access the deferred Android detector-calibration group for this proposal absent a new approved protocol.

## Priority 5 — Similarity-guided investigation and data selection

Study whether exact retrieval can help an analyst prioritize novel or ambiguous captures, identify redundant records, or select representative training data. Begin with a retrospective, label-blind protocol and independent package/session units. Avoid turning a similarity score into a detector or update decision without separately measured utility and false-negative costs.

## Priority 6 — Retraining integration only if evidence justifies it

If retrieval shows a reliable and independent benefit under Priority 4/5, test whether it improves a specific adaptive decision. Keep PSI, retrieval and RF fitting separable; measure end-to-end memory and quality on the same split; preserve validation-set separation. The negative Part A/Part C findings and current memory limits argue against assuming a gain.

## Priority 7 — Broader Android data

The Android pilot has only 32 adware apps in nine families and substantial recording-date overlap. A meaningful replication needs more independent packages, families, devices and recording sessions with session metadata retained. The currently proposed detector-calibration check is deferred, not approved. Do not compensate for limited app counts by running full OOF on the same 579 training captures; that does not create independent apps.

## Deferred or rejected ideas

| Idea | Status / reason |
|---|---|
| CQF | Not implemented. Current exact key-to-class map is dense; no evidence here shows a CQF is needed or beneficial. |
| MST | Not implemented; the M4-M1 size gate failed (MST was about 1.7–2× larger than plain bitmaps in the tested gate). CIC prototype is recorded as “do not adopt.” |
| LSH | Investigated as a separate feasibility gate; not implemented and outside the current exact-retrieval direction. Exactness/memory contribution is already the focus. |
| TAGE | Not part of current Android scope; no new classifier architecture is warranted by the small, confounded pilot. |
| Full Android OOF | Not planned: it would reduce flow sampling noise but add no independent apps to the app-cluster uncertainty. The immediate external evaluation was later deferred. |
| New classifiers/combiners | Not justified; preserve the unchanged RF and existing small combiner so the exploratory question remains bounded. |
| Spark redesign | Existing Spark serves as a baseline. Current evidence points to overhead and slower retrieval; redesign is not needed to answer E-A1 or prove RRR integration. |
| Production/online serving | Outside the research evidence: M4 retrieval and Android similarity are offline; no service-level or real-time validation. |
