//! Byte-for-byte comparison against fixtures exported by `experiments/rust_parity.py`.
//!
//! Layout: `DIR/<case>/{reference,counts[,queries]}.npy`, `DIR/<case>/variants.txt` with one variant per
//! line (`<id> <kind> key=value ...`), and the Python outputs under `DIR/<case>/expected/<id>/**.npy`.
//! Every expected file must be produced with the same dtype, shape and bytes, and no extra file may be
//! produced. `error` and `knn-error` variants pass only when loading, building or scoring is rejected.
//!
//! `experiments/rust_knn_parity.py` adds `labels.npy` and the kinds `knn` (votes and wire counters),
//! `knn-histogram` (histogram cells) and `knn-error`; its `index method=bitmap-opt` variants use the
//! same `index` path as every other retrieval arm.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use crate::arrays::ArrayRef;
use crate::error::{err, Error, Result};
use crate::inverted::Work;
use crate::knn::{merge_histograms, KnnIndex, Method, RetrievalStats, Shard};
use crate::bitmap_knn::BitmapKnnIndex;
use crate::methods::{AnyIndex, Params};
use crate::npy::{self, AnyMatrix, Npy};
use crate::partition::{merge_summaries, refine_partition_direct, refine_partition_word, PartitionSummary, Strategy};
use crate::with_matrix;

#[derive(Debug, Default)]
pub struct Report {
    pub cases: usize,
    pub variants: usize,
    pub files: usize,
    pub bytes: u64,
    pub failures: Vec<String>,
}

struct Variant {
    id: String,
    kind: String,
    params: BTreeMap<String, String>,
}

fn parse_variants(text: &str) -> Result<Vec<Variant>> {
    let mut out = Vec::new();
    for line in text.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#')) {
        let mut parts = line.split_whitespace();
        let (id, kind) = match (parts.next(), parts.next()) {
            (Some(id), Some(kind)) => (id.to_string(), kind.to_string()),
            _ => return err(format!("bad variant line: {line}")),
        };
        let mut params = BTreeMap::new();
        for p in parts {
            let (k, v) = p.split_once('=').ok_or_else(|| Error(format!("bad parameter {p} in: {line}")))?;
            params.insert(k.to_string(), v.to_string());
        }
        out.push(Variant { id, kind, params });
    }
    Ok(out)
}

fn usize_param(v: &Variant, key: &str) -> Result<Option<usize>> {
    v.params
        .get(key)
        .map(|s| s.parse::<usize>().map_err(|_| Error(format!("{}: bad {key}={s}", v.id))))
        .transpose()
}

fn param<'a>(v: &'a Variant, key: &str) -> Result<&'a str> {
    v.params.get(key).map(String::as_str).ok_or_else(|| Error(format!("{}: missing {key}", v.id)))
}

struct Inputs {
    reference: Result<AnyMatrix>,
    counts: Result<Vec<i64>>,
    queries: Option<Result<AnyMatrix>>,
    labels: Option<Result<Vec<i64>>>,
}

fn load_inputs(case: &Path) -> Inputs {
    let reference = npy::read(case.join("reference.npy")).and_then(|a| a.to_matrix());
    let counts = npy::read(case.join("counts.npy")).and_then(|a| {
        if a.shape.len() != 1 {
            return err("invalid feature bin counts");
        }
        a.to_i64()
    });
    let qpath = case.join("queries.npy");
    let queries = qpath.exists().then(|| npy::read(&qpath).and_then(|a| a.to_matrix()));
    let lpath = case.join("labels.npy");
    let labels = lpath.exists().then(|| npy::read(&lpath).and_then(|a| a.to_i64()));
    Inputs { reference, counts, queries, labels }
}

fn summary_outputs(s: &PartitionSummary) -> Vec<(String, Npy)> {
    vec![
        ("token_class".into(), Npy::from_array(&[s.token_class.len()], ArrayRef::U32(&s.token_class))),
        ("token_count".into(), Npy::from_array(&[s.token_count.len()], ArrayRef::U32(&s.token_count))),
    ]
}

fn index_params(v: &Variant) -> Result<Params> {
    Ok(Params {
        query_block: usize_param(v, "query_block")?,
        ref_chunk: usize_param(v, "ref_chunk")?,
        build_chunk: usize_param(v, "build_chunk")?,
        query_word_chunk: usize_param(v, "query_word_chunk")?,
    })
}

fn run_index(v: &Variant, inputs: &Inputs) -> Result<Vec<(String, Npy)>> {
    let method = param(v, "method")?;
    let params = index_params(v)?;
    let reference = inputs.reference.as_ref().map_err(Clone::clone)?;
    let counts = inputs.counts.as_ref().map_err(Clone::clone)?;
    let mut index = with_matrix!(reference, |r| AnyIndex::build(method, r, counts, params))?;
    let mut outputs: Vec<(String, Npy)> = index
        .arrays()
        .into_iter()
        .map(|(name, shape, a)| (format!("arrays/{name}"), Npy::from_array(&shape, a)))
        .collect();
    if let Some(queries) = &inputs.queries {
        let queries = queries.as_ref().map_err(Clone::clone)?;
        let mut work = Work::default();
        let counts_work = index.counts_work();
        let scores = with_matrix!(queries, |q| index.score(q, counts_work.then_some(&mut work)))?;
        outputs.push(("scores".into(), Npy::from_array(&[scores.len()], ArrayRef::F64(&scores))));
        if counts_work {
            let w = [work.traversals, work.entries, work.missing_traversals, work.missing_entries].map(|x| x as i64);
            outputs.push(("work".into(), Npy::from_array(&[4], ArrayRef::I64(&w))));
        }
    }
    Ok(outputs)
}

fn run_partition(v: &Variant, inputs: &Inputs, layout: &[u32]) -> Result<PartitionSummary> {
    let reference = inputs.reference.as_ref().map_err(Clone::clone)?;
    match Strategy::parse(param(v, "strategy")?)? {
        Strategy::Direct => with_matrix!(reference, |r| refine_partition_direct(r, layout)),
        Strategy::Word => {
            let bits = usize_param(v, "word_bits")?.unwrap_or(64) as u32;
            with_matrix!(reference, |r| refine_partition_word(r, layout, bits))
        }
    }
}

fn layout_of(inputs: &Inputs) -> Result<Vec<u32>> {
    let counts = inputs.counts.as_ref().map_err(Clone::clone)?;
    let mut offsets = vec![0u32];
    for &c in counts {
        offsets.push(offsets.last().expect("nonempty") + u32::try_from(c).map_err(|_| Error("bad counts".into()))?);
    }
    Ok(offsets)
}

fn run_merge(v: &Variant, inputs: &Inputs, layout: &[u32]) -> Result<PartitionSummary> {
    let reference = inputs.reference.as_ref().map_err(Clone::clone)?;
    let splits: Vec<usize> = param(v, "splits")?
        .split(',')
        .map(|s| s.parse().map_err(|_| Error(format!("{}: bad splits", v.id))))
        .collect::<Result<_>>()?;
    let strategies: Vec<Strategy> = param(v, "strategies")?.split(',').map(Strategy::parse).collect::<Result<_>>()?;
    with_matrix!(reference, |r| {
        let mut bounds = vec![0usize];
        bounds.extend(&splits);
        bounds.push(r.rows());
        let mut merged: Option<PartitionSummary> = None;
        for (i, w) in bounds.windows(2).enumerate() {
            let shard = r.slice_rows(w[0], w[1]);
            let summary = match strategies[i % strategies.len()] {
                Strategy::Direct => refine_partition_direct(shard, layout)?,
                Strategy::Word => refine_partition_word(shard, layout, 64)?,
            };
            merged = Some(match merged {
                None => summary,
                Some(left) => merge_summaries(&left, &summary)?,
            });
        }
        Ok::<_, Error>(merged.expect("at least one shard"))
    })
}

fn parse_configs(spec: &str) -> Result<Vec<(i64, i64)>> {
    spec.split('/')
        .map(|c| {
            let (k, r) = c.split_once(':').ok_or_else(|| Error(format!("bad configuration {c}")))?;
            Ok((k.parse().map_err(|_| Error(format!("bad k {k}")))?, r.parse().map_err(|_| Error(format!("bad radius {r}")))?))
        })
        .collect()
}

/// `none` = direct; otherwise `start:stop:step` slices separated by `/` (an empty list is allowed).
fn parse_shards(spec: &str) -> Result<Option<Vec<Shard>>> {
    if spec == "none" {
        return Ok(None);
    }
    let parse = |s: &str| s.parse::<usize>().map_err(|_| Error(format!("bad shard bound {s}")));
    spec.split('/')
        .filter(|p| !p.is_empty())
        .map(|p| match p.split(':').collect::<Vec<_>>()[..] {
            [a, b, s] => Shard::new(parse(a)?, parse(b)?, parse(s)?),
            _ => err(format!("bad shard {p}")),
        })
        .collect::<Result<Vec<_>>>()
        .map(Some)
}

fn knn_index(v: &Variant, inputs: &Inputs) -> Result<KnnIndex> {
    let reference = inputs.reference.as_ref().map_err(Clone::clone)?;
    let counts = inputs.counts.as_ref().map_err(Clone::clone)?;
    let labels = inputs.labels.as_ref().ok_or_else(|| Error("missing labels.npy".into()))?.as_ref().map_err(Clone::clone)?;
    let classes = match v.params.get("classes").map(String::as_str) {
        None | Some("none") => None,
        Some(c) => Some(c.parse::<u64>().map_err(|_| Error(format!("bad classes {c}")))?),
    };
    let p = index_params(v)?;
    with_matrix!(reference, |r| KnnIndex::new(
        r,
        counts,
        labels,
        classes,
        p.query_block.unwrap_or(32),
        p.ref_chunk.unwrap_or(2048),
        p.build_chunk.unwrap_or(4096)
    ))
}

fn run_knn(v: &Variant, inputs: &Inputs) -> Result<Vec<(String, Npy)>> {
    let mut index = knn_index(v, inputs)?;
    let queries = inputs.queries.as_ref().ok_or_else(|| Error("missing queries.npy".into()))?.as_ref().map_err(Clone::clone)?;
    let configs = parse_configs(param(v, "configs")?)?;
    let method = Method::parse(v.params.get("method").map_or("partition", String::as_str))?;
    let shards = parse_shards(v.params.get("shards").map_or("none", String::as_str))?;
    let mut stats = RetrievalStats::default();
    let votes = with_matrix!(queries, |q| index.retrieve_many(q, &configs, method, shards.as_deref(), &mut stats))?;
    let wire = [stats.wire_bytes, stats.messages, stats.largest_message_bytes].map(|x| x as i64);
    Ok(vec![
        ("votes".into(), Npy::from_array(&[votes.configs, votes.queries, votes.classes], ArrayRef::I64(&votes.data))),
        ("wire".into(), Npy::from_array(&[3], ArrayRef::I64(&wire))),
    ])
}

fn run_knn_histogram(v: &Variant, inputs: &Inputs) -> Result<Vec<(String, Npy)>> {
    let mut index = knn_index(v, inputs)?;
    let queries = inputs.queries.as_ref().ok_or_else(|| Error("missing queries.npy".into()))?.as_ref().map_err(Clone::clone)?;
    let limit = match param(v, "max_distance")? {
        "none" => None,
        m => Some(m.parse::<i64>().map_err(|_| Error(format!("bad max_distance {m}")))?),
    };
    let hist = match parse_shards(v.params.get("shards").map_or("none", String::as_str))? {
        None => with_matrix!(queries, |q| index.histogram(q, limit))?,
        Some(parts) => merge_histograms(with_matrix!(queries, |q| index.shard_histograms(q, &parts, limit))?)?,
    };
    let counts: Vec<i64> = hist.counts.iter().map(|&c| c as i64).collect();
    Ok(vec![("counts".into(), Npy::from_array(&[hist.queries, hist.classes, hist.max_distance + 1], ArrayRef::I64(&counts)))])
}

fn run_variant(v: &Variant, inputs: &Inputs) -> Result<Vec<(String, Npy)>> {
    match v.kind.as_str() {
        "bitmap-knn" => {
            let reference = inputs.reference.as_ref().map_err(Clone::clone)?;
            let counts = inputs.counts.as_ref().map_err(Clone::clone)?;
            let labels = inputs.labels.as_ref().ok_or_else(|| Error("missing labels".into()))?.as_ref().map_err(Clone::clone)?;
            let queries = inputs.queries.as_ref().ok_or_else(|| Error("missing queries".into()))?.as_ref().map_err(Clone::clone)?;
            let classes = usize_param(v, "classes")?.ok_or_else(|| Error("missing classes".into()))?;
            let radius = usize_param(v, "radius")?.ok_or_else(|| Error("missing radius".into()))?;
            let index = with_matrix!(reference, |r| BitmapKnnIndex::new(r, counts, labels, classes, param(v, "color")? == "1"))?;
            let hist = with_matrix!(queries, |q| index.histogram(q, radius))?;
            let votes = hist.votes(&parse_configs(param(v, "configs")?)?)?;
            let cells: Vec<i64> = hist.counts.iter().map(|&x| x as i64).collect();
            Ok(vec![
                ("counts".into(), Npy::from_array(&[hist.queries, hist.classes, radius + 1], ArrayRef::I64(&cells))),
                ("votes".into(), Npy::from_array(&[votes.configs, votes.queries, votes.classes], ArrayRef::I64(&votes.data))),
            ])
        }
        "index" | "error" => run_index(v, inputs),
        "knn" | "knn-error" => run_knn(v, inputs),
        "knn-histogram" => run_knn_histogram(v, inputs),
        "partition" => Ok(summary_outputs(&run_partition(v, inputs, &layout_of(inputs)?)?)),
        "merge" => Ok(summary_outputs(&run_merge(v, inputs, &layout_of(inputs)?)?)),
        other => err(format!("{}: unknown variant kind {other}", v.id)),
    }
}

fn expected_files(dir: &Path, prefix: &str, out: &mut BTreeMap<String, PathBuf>) -> Result<()> {
    if !dir.exists() {
        return Ok(());
    }
    let mut entries: Vec<_> = fs::read_dir(dir)?.collect::<std::io::Result<_>>()?;
    entries.sort_by_key(|e| e.file_name());
    for entry in entries {
        let name = entry.file_name().to_string_lossy().into_owned();
        let path = entry.path();
        if path.is_dir() {
            expected_files(&path, &format!("{prefix}{name}/"), out)?;
        } else if let Some(stem) = name.strip_suffix(".npy") {
            out.insert(format!("{prefix}{stem}"), path);
        }
    }
    Ok(())
}

fn first_difference(expected: &Npy, actual: &Npy) -> String {
    if expected.descr != actual.descr {
        return format!("dtype {} != expected {}", actual.descr, expected.descr);
    }
    if expected.shape != actual.shape {
        return format!("shape {:?} != expected {:?}", actual.shape, expected.shape);
    }
    let size = expected.descr[2..].parse::<usize>().unwrap_or(1).max(1);
    let at = expected.bytes.iter().zip(&actual.bytes).position(|(a, b)| a != b).unwrap_or(0) / size;
    let differing = expected.bytes.chunks(size).zip(actual.bytes.chunks(size)).filter(|(a, b)| a != b).count();
    format!("{differing} element(s) differ, first at flat index {at}")
}

/// Run every case under `dir`; `log` receives one line per case.
pub fn run(dir: &Path, mut log: impl FnMut(&str)) -> Result<Report> {
    let mut report = Report::default();
    let mut cases: Vec<PathBuf> = fs::read_dir(dir)
        .map_err(|e| Error(format!("{}: {e}", dir.display())))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.join("variants.txt").is_file())
        .collect();
    cases.sort();
    if cases.is_empty() {
        return err(format!("no parity cases under {}", dir.display()));
    }
    for case in cases {
        let name = case.file_name().expect("case dir").to_string_lossy().into_owned();
        let inputs = load_inputs(&case);
        let variants = parse_variants(&fs::read_to_string(case.join("variants.txt"))?)?;
        let before = report.failures.len();
        for v in &variants {
            report.variants += 1;
            let label = format!("{name}/{}", v.id);
            let mut expected = BTreeMap::new();
            expected_files(&case.join("expected").join(&v.id), "", &mut expected)?;
            let result = run_variant(v, &inputs);
            if v.kind == "error" || v.kind == "knn-error" {
                match result {
                    Err(_) => {}
                    Ok(_) => report.failures.push(format!("{label}: expected a rejection, got a result")),
                }
                continue;
            }
            let actual = match result {
                Ok(a) => a,
                Err(e) => {
                    report.failures.push(format!("{label}: error: {e}"));
                    continue;
                }
            };
            let actual: BTreeMap<String, Npy> = actual.into_iter().collect();
            for key in expected.keys().filter(|k| !actual.contains_key(*k)) {
                report.failures.push(format!("{label}: missing output {key}"));
            }
            for key in actual.keys().filter(|k| !expected.contains_key(*k)) {
                report.failures.push(format!("{label}: unexpected output {key}"));
            }
            for (key, path) in &expected {
                let Some(got) = actual.get(key) else { continue };
                let want = npy::read(path)?;
                report.files += 1;
                report.bytes += want.bytes.len() as u64;
                if want != *got {
                    report.failures.push(format!("{label}: {key}: {}", first_difference(&want, got)));
                }
            }
        }
        report.cases += 1;
        let failed = report.failures.len() - before;
        log(&format!(
            "{name}: {} variant(s), {}",
            variants.len(),
            if failed == 0 { "identical".to_string() } else { format!("{failed} FAILURE(S)") }
        ));
    }
    Ok(report)
}
