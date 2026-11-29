# Limits of the implementation and evidence

- Tested on loopback with real worker processes. The historical AWS A–D campaign does not validate Mt,
  remote failure recovery, IMDS/SSH setup, S3 distribution, sustained EC2 latency or scaling efficiency.
- Mt is the repository's Mantis-inspired **plain token bitmap**, not the biological Mantis application.
  No distributed RRR selector, AppMax service, HNSW index, rank-ordered neighbor IDs or automatic backend
  selection. RRR remains an optional future study outside this comparison.
- Complete categorical references with 1–15 bins per feature; Mt reads C-order signed byte/little-endian
  int16 references. Negative query sentinel `-1` is missing, not a bin match. Population and frame limits
  still apply. `--cells-out` requires HST1; direct mode emits votes only. Mt/Ck cells outside the requested
  cutoff are not an oracle for other queries/configurations or per-class minima.
- Mt rebuilds its file every epoch, even for mmap. Memory includes scratch construction, mmap/page cache
  and transient query planes. Logical index size is not whole-process RSS; summed process maxima are not
  host peak. Chunk padding can dominate at small N/W. Keep a common cache policy and report build and
  serving separately.
- No replication, retries, authentication, rebalancing or degraded-mode answers. Use an isolated trusted
  network. Do not mutate reference arrays between checksum and streamed build. A hard kill/machine failure
  may leave Mt scratch or incomplete metrics; per-file atomic vote/cell publication is not a multi-file
  transaction. Only successful oracle verification admits the epoch.
- The A/B is closed-loop with one outstanding batch. No queueing/overload SLO, NIC saturation measurement
  or local-to-EC2 speed equivalence is implied. Uncertainty across instances and repetitions matters.
- A 64-query real-data smoke check cannot establish five-fold AUROC, production latency tails, transfer
  rights, an AWS budget or owner approval. The [native full results](FINDINGS.md) apply to this one instance, frozen 1,024-query prefixes and loopback deployment.
