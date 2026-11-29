"""Exact retrieval backend adapters behind `pipeline.kernel.retrieval.RetrievalBackend` (integration branch).

Nothing here changes the coordinator: it still only opens the slot before the first batch, closes it after the last
and records `describe()`. The adapter calls the `mantis_bench` executable of `experiment/aws-mantis-bitmap-integration`
(pinned by SHA-256) once per `query` call over `.npy` files (transport ``cli``):

* ``mantis_plain`` (Mt, Plain/Tokens), ``mantis_rrr`` (RRR/Tokens) and ``rrr_classes`` (RRR, class groups) query a
  persisted Mantis index file and ``packed`` the streamed E-A1 4-bit packed file; each file is built once at `open`
  (or adopted with `prebuilt_index`) and loaded by every call.
* ``bitmap_kstop`` (Ck) has no index file format: every call re-streams the reference and rebuilds Ck
  (`ck-stream`), so its per-call build time is part of the answer cost (offline/batch use).

The HST1 TCP service (`flow_distributed worker`) is **not** an adapter transport: a worker accepts exactly one
coordinator connection and exits after its Shutdown frame (benchmark epochs), so a persistent multi-batch session
would need a Python HST1 client or a multi-session worker, neither of which exists.

Semantics are the contract in docs/developer/retrieval-integration.md: distance = number of query-valid features
whose bins differ (query -1 skipped; an unseen bin is a mismatch); one neutral class; tie-inclusive k cutoffs; no
approximation. Queries whose features are all missing are **rejected** by default: the Rust backends return empty
cells for them (d1 = -1) whereas the pipeline oracle `distance_histogram` puts every row at distance 0 (d1 = 0), so
neither answer is silently chosen. `all_missing='empty'` opts into the Rust convention explicitly.
"""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

import numpy as np

from pipeline.kernel.retrieval import CONTRACT_VERSION, RetrievalBackend, RetrievalResult, verify_against_oracle

ADAPTER_VERSION = 1
# pipeline backend name -> {transport: Rust selector}
BACKENDS = {
    'bitmap_kstop': {'cli': 'ck-stream'},
    'mantis_plain': {'cli': ('plain', 'tokens')},
    'mantis_rrr': {'cli': ('rrr', 'tokens')},
    'rrr_classes': {'cli': ('rrr', 'classes')},
    'packed': {'cli': 'packed'},
}
LETTERS = {'bitmap_kstop': 'Ck', 'mantis_plain': 'Mt', 'mantis_rrr': 'Mr', 'rrr_classes': 'Mrc', 'packed': 'B'}
FULL_HISTOGRAM = {'packed'}   # returns every distance level; k-stop backends are exact only through the cutoff
MAX_BINS = 15


class BackendError(RuntimeError):
    pass


def sha256_file(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _metrics(text):
    out = {}
    for line in text.splitlines():
        key, _, value = line.partition(' ')
        if key and value and ' ' not in key:
            out[key] = value.strip()
    return out


def _run(cmd, log, timeout):
    t0, c0 = time.perf_counter(), os.times()
    with log.open('a') as stream:
        stream.write('$ ' + ' '.join(map(str, cmd)) + '\n')
        stream.flush()
        proc = subprocess.run([str(c) for c in cmd], stdout=subprocess.PIPE, stderr=stream, text=True, timeout=timeout)
        stream.write(proc.stdout)
    c1 = os.times()
    if proc.returncode != 0:
        raise BackendError(f'{Path(cmd[0]).name} {cmd[1]} failed with exit {proc.returncode}; see {log}')
    return proc.stdout, dict(wall_s=time.perf_counter() - t0,
                             child_cpu_s=(c1.children_user - c0.children_user) + (c1.children_system - c0.children_system))


class RustRetrieval(RetrievalBackend):
    """One backend over one immutable, complete, binned reference (int8/int16 [N, F] `.npy`) and its bin counts.

    `binaries`: {'mantis_bench': (path, sha256)}; verified at `open`.
    `oracle_check`: optional (queries int8 [m, F], oracle cells [m, F + 1], configs) run at `open` through
    `verify_against_oracle`; any mismatch closes the backend and raises (fail closed).
    """

    def __init__(self, backend, transport, binaries, reference, counts, work_dir, *, prebuilt_index=None,
                 mantis_mode='heap', mantis_batch=8, chunk_rows=64_512, oracle_check=None, all_missing='reject',
                 timeout_s=3600.0, contract_version=CONTRACT_VERSION):
        if contract_version != CONTRACT_VERSION:
            raise BackendError(f'contract version {contract_version!r} != pipeline {CONTRACT_VERSION!r}')
        if backend not in BACKENDS:
            raise BackendError(f'unknown backend {backend!r}; available: {sorted(BACKENDS)}')
        if transport not in BACKENDS[backend]:
            raise BackendError(f'backend {backend!r} has no {transport!r} transport; available: {sorted(BACKENDS[backend])}')
        if all_missing not in ('reject', 'empty'):
            raise BackendError("all_missing must be 'reject' or 'empty'")
        self.backend, self.transport, self.selector = backend, transport, BACKENDS[backend][transport]
        self.binaries = binaries
        self.reference, self.counts = Path(reference), Path(counts)
        self.work = Path(work_dir)
        self.prebuilt_index = Path(prebuilt_index) if prebuilt_index else None
        self.mantis_mode, self.mantis_batch, self.chunk_rows = mantis_mode, mantis_batch, chunk_rows
        self.oracle_check, self.all_missing, self.timeout = oracle_check, all_missing, timeout_s
        self.info = {'backend': backend, 'letter': LETTERS[backend], 'transport': transport,
                     'contract_version': CONTRACT_VERSION, 'adapter_version': ADAPTER_VERSION,
                     'outputs': 'full histogram' if backend in FULL_HISTOGRAM else 'k-stop cells (exact through cutoff)',
                     'calls': 0, 'opened': False}

    # ---------------------------------------------------------------------------------------------- lifecycle
    def describe(self):
        return json.loads(json.dumps(self.info, default=str))

    def _binary(self, name):
        path, digest = self.binaries[name]
        got = sha256_file(path)
        if got != digest:
            raise BackendError(f'{name}: SHA-256 {got} does not match the pinned {digest}')
        self.info.setdefault('binaries', {})[name] = {'path': str(path), 'sha256': got}
        return Path(path)

    def open(self):
        if self.info['opened']:
            raise BackendError('backend is already open')
        self.work.mkdir(parents=True, exist_ok=True)
        self.log = self.work / 'backend.log'
        counts = np.load(self.counts, allow_pickle=False).astype(np.int64)
        reference = np.load(self.reference, mmap_mode='r', allow_pickle=False)
        if reference.ndim != 2 or reference.shape[1] != len(counts) or reference.dtype not in (np.int8, np.int16):
            raise BackendError('reference must be an int8/int16 [N, F] matrix matching counts')
        if (counts < 1).any() or (counts > MAX_BINS).any():
            raise BackendError(f'bin counts must be in 1..{MAX_BINS}')
        for a in range(0, len(reference), 1 << 20):        # bounded completeness check
            block = np.asarray(reference[a:a + (1 << 20)])
            if (block < 0).any() or (block >= counts).any():
                raise BackendError('reference must be complete and inside its bin counts')
        self.features, self.rows = int(len(counts)), int(len(reference))
        self.info.update(rows=self.rows, features=self.features, reference_sha256=sha256_file(self.reference),
                         counts_sha256=sha256_file(self.counts), work_dir=str(self.work))
        t = time.perf_counter()
        try:
            self._open_cli()
            self.info['open_s'] = time.perf_counter() - t
            self.info['opened'] = True
            if self.oracle_check is not None:
                queries, cells, configs = self.oracle_check
                result = self.query_arrays(np.asarray(queries), tuple(configs), ('d1', 'cells', 'votes'))
                verify_against_oracle(result, cells, configs)
                self.info['oracle_check'] = {'queries': int(len(queries)), 'configs': [list(c) for c in configs],
                                             'passed': True}
        except BaseException:
            self.close()
            raise

    def _open_cli(self):
        bench = self._binary('mantis_bench')
        if self.selector == 'ck-stream':
            self.info['index'] = {'kind': 'none: Ck is rebuilt from the reference on every call'}
            return
        if self.prebuilt_index is not None:
            index = self.prebuilt_index
            self.info['index'] = {'prebuilt': True}
        else:
            index = self.work / ('packed.idx' if self.selector == 'packed' else f'mantis-{self.selector[0]}-{self.selector[1]}.idx')
            if index.exists():
                raise BackendError(f'{index} already exists; use prebuilt_index to adopt it')
            if self.selector == 'packed':
                cmd = [bench, 'packed-build', '--reference', self.reference, '--counts', self.counts, '--classes', 1,
                       '--chunk-rows', self.chunk_rows, '--out', index]
            else:
                layout, grouping = self.selector
                cmd = [bench, 'build', '--reference', self.reference, '--counts', self.counts, '--classes', 1,
                       '--layout', layout, '--grouping', grouping, '--chunk-rows', self.chunk_rows, '--out', index]
            out, cost = _run(cmd, self.log, self.timeout)
            self.info['index'] = {'prebuilt': False, 'build': {**cost, **_metrics(out)}}
        self.index = index
        self.info['index'].update(path=str(index), sha256=sha256_file(index), bytes=index.stat().st_size,
                                  mode=self.mantis_mode if self.selector != 'packed' else 'heap')

    def close(self):
        self.info['opened'] = False

    # ------------------------------------------------------------------------------------------------- query
    def query(self, request):
        return self.query_arrays(request.queries, tuple(request.configs), tuple(request.want))

    def query_arrays(self, queries, configs, want):
        if not self.info['opened']:
            raise BackendError('backend is not open')
        queries = np.ascontiguousarray(queries)
        if queries.dtype != np.int8 or queries.ndim != 2 or queries.shape[1] != self.features:
            raise BackendError(f'queries must be int8 [n, {self.features}]')
        if (queries < -1).any():
            raise BackendError('query bins must be >= -1 (-1 = missing)')
        empty = ~(queries >= 0).any(axis=1)
        if empty.any() and self.all_missing == 'reject':
            raise BackendError(f'{int(empty.sum())} queries have no valid feature (all_missing=reject)')
        width = self.features + 1
        resolved = [(int(k), width - 1 if r is None else int(r)) for k, r in configs]
        if any(k < 1 or not 0 <= r <= self.features for k, r in resolved):
            raise BackendError('configs need k >= 1 and 0 <= r <= F')
        extra = 'd1' in want and (1, self.features) not in resolved
        sent = resolved + ([(1, self.features)] if extra else [])
        call = Path(tempfile.mkdtemp(prefix='call-', dir=self.work))
        try:
            qpath, votes_path, cells_path = call / 'queries.npy', call / 'votes.npy', call / 'cells.npy'
            np.save(qpath, queries)
            bench = Path(self.binaries['mantis_bench'][0])
            common = ['--queries', qpath, '--configs', '/'.join(f'{k}:{r}' for k, r in sent),
                      '--window', max(1, len(queries)), '--warmup', 0, '--singles', 0,
                      '--votes', votes_path, '--cells', cells_path]
            if self.selector == 'ck-stream':
                cmd = [bench, 'ck-stream', '--reference', self.reference, '--counts', self.counts,
                       '--chunk-rows', self.chunk_rows] + common
            elif self.selector == 'packed':
                cmd = [bench, 'packed-query', '--index', self.index] + common
            else:
                cmd = [bench, 'query', '--index', self.index, '--mode', self.mantis_mode,
                       '--batch', self.mantis_batch] + common
            stdout, cost = _run(cmd, self.log, self.timeout)
            votes = np.load(votes_path, allow_pickle=False).astype(np.int64)
            cells = np.load(cells_path, allow_pickle=False).astype(np.int64)
            reported = _metrics(stdout)
        finally:
            shutil.rmtree(call, ignore_errors=True)
        n = len(queries)
        if votes.shape != (len(sent), n, 1) or cells.shape != (n, 1, width):
            raise BackendError(f'unexpected output shapes votes {votes.shape} cells {cells.shape}')
        occupied = cells[:, 0, :] > 0
        d1 = np.where(occupied.any(axis=1), occupied.argmax(axis=1), -1).astype(np.int32)
        self.info['calls'] += 1
        return RetrievalResult(
            d1=d1 if 'd1' in want else None,
            cells=cells if 'cells' in want else None,
            votes=votes[:len(resolved)] if 'votes' in want else None,
            meta={'transport': self.transport, 'process': cost, 'reported': reported, 'queries': n,
                  'configs_sent': sent, 'all_missing_queries': int(empty.sum())})


def from_config(retrieval_cfg, *, binaries, reference, counts, work_dir, oracle_check=None):
    """Pipeline `retrieval` section -> backend or None. Never substitutes: an unknown name or transport raises.

    Recognised keys: enabled, backend, transport (cli), prebuilt_index, mantis_mode, all_missing.
    `role` and the arm's conditional (retrieval_calibration) are enforced by the registry, not here."""
    if not retrieval_cfg.get('enabled') or retrieval_cfg.get('backend', 'none') == 'none':
        return None
    transport = retrieval_cfg.get('transport', 'cli')
    return RustRetrieval(retrieval_cfg['backend'], transport, binaries, reference, counts, work_dir,
                         prebuilt_index=retrieval_cfg.get('prebuilt_index'),
                         mantis_mode=retrieval_cfg.get('mantis_mode', 'heap'),
                         all_missing=retrieval_cfg.get('all_missing', 'reject'), oracle_check=oracle_check)


def stage_reference(X_ref, edges, names, out_dir):
    """Bin a workload's REF features with its own schema edges (drift_psi.bin_indices), as the monitor does.

    Writes reference.npy (int8, complete), counts.npy and reference.json; returns their paths. The rows must already
    be the workload's TRAIN ranks < REF rows in rank order (`HistoricalReference.reference()`)."""
    import pandas as pd
    from drift_detection.drift_psi import bin_indices
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=False)
    ref = {n: {'edges': edges[n]} for n in names}
    b = bin_indices(ref, pd.DataFrame(np.asarray(X_ref), columns=names))
    if (b < 0).any():
        raise BackendError('REF rows contain missing values; retrieval references must be complete')
    counts = np.array([len(edges[n]) + 1 for n in names], np.int64)
    if (counts > MAX_BINS).any():
        raise BackendError(f'a feature has more than {MAX_BINS} bins')
    np.save(out / 'reference.npy', b.astype(np.int8))
    np.save(out / 'counts.npy', counts)
    record = {'features': list(names), 'rows': int(len(b)), 'reference_sha256': sha256_file(out / 'reference.npy'),
              'counts_sha256': sha256_file(out / 'counts.npy'), 'binning': 'drift_psi.bin_indices, side=left'}
    (out / 'reference.json').write_text(json.dumps(record, indent=1) + '\n')
    return out / 'reference.npy', out / 'counts.npy'
