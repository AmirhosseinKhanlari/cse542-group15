"""Experiment kernel components shared by every arm (docs/plans/pipeline-ablation-architecture.md section 4).

Implemented in milestone M1: `model` (multi-class Random Forest over a fixed global label space) and `frozen`
(the B0 frozen-inference path: train, online replay, post-hoc evaluation). Monitor, retrieval, label store, trigger,
gate and parallel workers are later milestones; the runner refuses configurations that enable them.
"""
