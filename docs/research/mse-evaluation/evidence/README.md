# MSE output bundle

`run_manifest.json` is from the frozen analysis and records the output hashes and exact execution environment.
`source-output-SHA256SUMS.txt` is the generator's original output manifest; `predictions.csv.gz` is a deterministic,
level-9 gzip of its 34 MiB `predictions.csv`. Decompressing the committed gzip reproduces the source manifest hash.
Other CSV line endings were normalized to LF for Git; their values are unchanged. `SHA256SUMS` in this directory
verifies this portable bundle. No S3 upload was performed.
