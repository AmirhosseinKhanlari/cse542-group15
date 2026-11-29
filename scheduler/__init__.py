"""Lightweight distributed experiment scheduler around `python -m pipeline.bench`.

One coordinator and one or more workers communicate only through a store (S3 in AWS, a directory in tests).
The scheduler never imports the pipeline: it drives the pinned pipeline version through four CLI entry points
(`matrix --export-jobs`, `matrix --only CELL --results DIR`, `verify CELL_DIR`, `aggregate ROOTS --out DIR`).

Guide: docs/developer/aws-scheduler.md.
"""
