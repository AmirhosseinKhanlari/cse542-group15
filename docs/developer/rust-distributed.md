# Distributed Rust retrieval

Physical staging permutes position IDs using SplitMix64 Fisher–Yates (seed
542 by default) and splits them at `floor(i*N/W)`. Each `worker-NNNN/`
contains `reference.npy`, `labels.npy`, global `counts.npy`, and
`positions.npy`. With `--copies C`, position `j` denotes source row `j % Nbase`;
duplicate values retain distinct positions. Feature and label files preserve
their scalar dtypes. Labels and position IDs never enter distance calculations.

`manifest.txt` records the run ID, source file hashes, permutation algorithm,
seed and hash, global dimensions, per-shard class counts and file hashes.
The position assignment can be verified from this manifest without access
to reference features. A stage is usable only after the manifest is written.
