"""B1d on a running Spark standalone cluster (SPARK_MASTER_URL): fixture workload, PSI and drift events must equal B1.

Used with scripts/spark_gang_primary.sh and scripts/spark_gang_member.sh (localhost: SPARK_LOCAL_IP=127.0.0.1)."""
import json, os, sys, tempfile, hashlib
from pathlib import Path
sys.path.insert(0, os.getcwd())
from pipeline.kernel import aggregation, frozen, monitor
from pipeline.workload import generate
from pipeline.workload.source import HDF5DaySource
from tests.test_coordinator_cesnet import MODEL, RUN
from tests.test_retraining import DRIFT
from tests.test_workload_generator import small_spec, write_fixture
tmp = Path(tempfile.mkdtemp())
write_fixture(tmp / 'x.h5')
with HDF5DaySource(tmp / 'x.h5') as src:
    generate.build(small_spec(), src, tmp / 'w')
from pipeline.workload.reader import Workload
w = Workload(tmp / 'w')
model = frozen.train(tmp / 'w', MODEL, tmp / 'artifacts')
forest, record = frozen._load_model(model['path'], w)
cal = monitor.calibrate(w, forest, record, DRIFT, tmp / 'artifacts')
cfg = {'mode': 'sequential', 'executor': 'spark', 'workers': 1, 'source': 'store', 'partitions': 4,
       'spark': {'topology': 'standalone', 'workers': 1, 'cores_per_worker': 2, 'executor_memory': '1g'}}
prep = aggregation.prepare(w, w.feature_columns('B'), cal['path'], cfg, tmp / 'artifacts')
outs = {}
for name, comp, agg, pdir in (('b1', {'drift': {'enabled': True, 'mode': 'passive'}}, None, None),
                              ('b1d', {'drift': {'enabled': True, 'mode': 'passive', 'aggregation': 'distributed'}}, cfg, prep['path'])):
    out = tmp / name; out.mkdir()
    rec = frozen.online(tmp / 'w', model['path'], out, RUN, components=comp, monitor_dir=cal['path'], drift_cfg=DRIFT,
                        aggregation_cfg=agg, prepared_dir=pdir)
    outs[name] = (out, rec)
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
b1, b1d = outs['b1'][0], outs['b1d'][0]
a = outs['b1d'][1]['drift']['aggregation']
print(json.dumps({'master': a['spark']['resolved_conf'].get('spark.master'),
                  'psi_identical': sha(b1 / 'psi.npy') == sha(b1d / 'psi.npy'),
                  'drift_events_identical': sha(b1 / 'drift_events.jsonl') == sha(b1d / 'drift_events.jsonl'),
                  'executors': [e['id'] for e in a['spark']['metrics'].get('executors', [])],
                  'startup_s': a['startup_seconds'], 'monitor_ms_per_batch': outs['b1d'][1]['drift']['monitor_ms_per_batch']}))
