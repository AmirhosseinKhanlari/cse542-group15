//! Mantis-inspired, class-grouped RRR bitmap index for exact kNN, plus the plain and RRR-only layouts it is
//! compared with (plan: `experiments/cesnet-tls22/M4-M1-RUST-PLAN.md`). It ports Mantis's equivalence-class table,
//! abundance-ordered class IDs and RRR-63 class storage; it does **not** implement Mantis's CQF key map, Mantis-MST
//! or its decoded-class cache, so it is not the complete Mantis architecture.
//!
//! Mantis (splatlab/mantis, `coloreddbg.h` / `coloreddbg.cc` / `query.cc`) stores each distinct color class once
//! (equivalence classes, IDs reassigned by abundance), maps every key to its class ID, and keeps the class table in
//! `sdsl::rrr_vector<63>`, decoding 64-bit pieces on demand (`get_int(offset, 64)`). Here:
//!
//! * keys are (feature, bin) tokens and a class is a token's posting bitmap over the reference rows;
//! * the key map is a dense `u32` array (Mantis: a counting quotient filter over k-mer hashes; with at most a few
//!   hundred keys the dense array is the exact, minimal map);
//! * classes are found exactly (`refine_partition_word` per row chunk + `merge_summaries`), not by an unverified
//!   128-bit hash, and are renumbered by abundance (tokens per class, descending; ties by first token);
//! * the class table is one RRR-63 stream ([`crate::rrr`]) of fixed-length segments, segment `(chunk, group)` at
//!   block `(chunk * groups + group) * chunk_rows / 63`, built while the input streams (Mantis instead fills an
//!   uncompressed buffer of whole classes before serializing it);
//! * Mantis-MST is not ported (feasibility gate in the plan).
//!
//! `Grouping::Tokens` + `Layout::Rrr` is the **RRR-only baseline** (no equivalence classes): it is not Mantis.
//! `Grouping::ClassesCanonical` + `Layout::Rrr` adds exact class dedup (Mantis-inspired, M4-Q D ordering) to RRR.
//! `Grouping::Classes` + `Layout::Rrr` is the Mantis-inspired class-grouped RRR table with Mantis's abundance-ordered
//! class IDs (the `mantis` benchmark arm).
//! `Layout::Plain` stores raw words.
//!
//! The same file is read either into the heap (Model A) or memory-mapped (Model B: only touched pages become
//! resident). Queries use the k-aware extraction of `BitmapKnnIndex::histogram_kstop` and produce identical cells.

use std::fs::{self, File};
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use crate::bitsliced::{block_max, load, planes_for, BlockCounter, LANES};
use crate::error::{err, Result};
use crate::knn::Histogram;
use crate::matrix::{Bin, MatrixRef};
use crate::partition::{merge_summaries, refine_partition_word, PartitionSummary};
use crate::rrr::{Cursor, Encoder, RrrView, BLOCK};
use crate::stream::NpyRows;
use crate::validate::{self, SENTINEL};

/// lcm(63 * 64, 16 * 64): segments align to RRR blocks, 64-bit words and 16-word counter lanes.
pub const CHUNK_ROWS: usize = 64_512;
const MAGIC: u64 = 0x3130_534e_4d4b_4e42; // "BNKMNS01"
const VERSION: u64 = 1;
const HEADER_WORDS: usize = 14;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layout {
    Plain = 0,
    Rrr = 1,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Grouping {
    /// One bitmap per nonempty token (as `BitmapKnnIndex::new(.., color=false)`).
    Tokens = 0,
    /// One bitmap per exact equivalence class, IDs reassigned by abundance as Mantis does (`build_main`).
    Classes = 1,
    /// One bitmap per exact equivalence class in canonical first-token order: the Mantis-inspired grouping of
    /// `BitmapKnnIndex::new(.., color=true)`, without Mantis's abundance-ordered IDs.
    ClassesCanonical = 2,
}

pub struct BuildSpec<'a> {
    pub reference: &'a Path,
    /// Row-aligned int64 labels; `None` means every row has label 0.
    pub labels: Option<&'a Path>,
    pub counts: &'a [i64],
    pub classes: usize,
    pub layout: Layout,
    pub grouping: Grouping,
    pub chunk_rows: usize,
    pub out: &'a Path,
}

#[derive(Debug, Default, Clone)]
pub struct BuildReport {
    pub rows: usize,
    pub features: usize,
    pub tokens: usize,
    pub groups: usize,
    pub chunks: usize,
    pub blocks: u64,
    pub pass1_ns: u128,
    pub pass2_ns: u128,
    pub assemble_ns: u128,
    /// Bytes of the group bitmaps if stored uncompressed (groups x chunks x chunk_rows bits).
    pub plain_payload_bytes: u64,
    /// Bytes of the stored payload (plain words, or RRR classes + offsets + samples).
    pub payload_bytes: u64,
    pub file_bytes: u64,
    pub sections: Vec<(String, u64)>,
}

fn check_chunk_rows(chunk_rows: usize) -> Result<()> {
    if chunk_rows == 0 || chunk_rows % CHUNK_ROWS != 0 {
        return err(format!("chunk_rows must be a positive multiple of {CHUNK_ROWS}"));
    }
    Ok(())
}

/// Streams `(start_row, rows, labels)` chunks of the reference (and labels) to `f`.
fn for_each_chunk(
    reference: &Path,
    labels: Option<&Path>,
    features: usize,
    chunk_rows: usize,
    mut f: impl FnMut(usize, MatrixRef<'_, i8>, &[i64]) -> Result<()>,
) -> Result<usize> {
    let mut rows = NpyRows::open(reference)?;
    if rows.cols != features {
        return err("reference width does not match the bin counts");
    }
    let mut lab = labels.map(NpyRows::open).transpose()?;
    if let Some(l) = &lab {
        if l.rows != rows.rows {
            return err("labels and reference have different row counts");
        }
    }
    let total = rows.rows;
    let (mut buf, mut ybuf, zeros) = (Vec::new(), Vec::new(), vec![0i64; chunk_rows]);
    let mut start = 0;
    while rows.remaining() > 0 {
        let n = rows.next_i8(chunk_rows, &mut buf)?;
        let y: &[i64] = match &mut lab {
            Some(l) => {
                l.next_i64(chunk_rows, &mut ybuf)?;
                &ybuf
            }
            None => &zeros[..n],
        };
        f(start, MatrixRef::new(n, features, &buf)?, y)?;
        start += n;
    }
    Ok(total)
}

/// Token -> group map. Tokens: nonempty tokens numbered in token order. Classes: exact classes renumbered by
/// abundance (tokens per class, descending), ties by first token.
fn group_map(grouping: Grouping, token_count: &[u64], summary: Option<&PartitionSummary>) -> (Vec<u32>, usize) {
    let tokens = token_count.len();
    let mut map = vec![SENTINEL; tokens];
    match grouping {
        Grouping::Tokens => {
            let mut next = 0u32;
            for t in 0..tokens {
                if token_count[t] > 0 {
                    map[t] = next;
                    next += 1;
                }
            }
            (map, next as usize)
        }
        Grouping::ClassesCanonical => {
            let s = summary.expect("partition summary");
            let n = s.token_class.iter().filter(|&&c| c != SENTINEL).max().map_or(0, |&c| c as usize + 1);
            map.copy_from_slice(&s.token_class);
            (map, n)
        }
        Grouping::Classes => {
            let s = summary.expect("partition summary");
            let n = s.token_class.iter().filter(|&&c| c != SENTINEL).max().map_or(0, |&c| c as usize + 1);
            let mut abundance = vec![0usize; n];
            for &c in &s.token_class {
                if c != SENTINEL {
                    abundance[c as usize] += 1;
                }
            }
            // Canonical class IDs are already in first-token order, so a stable sort by abundance keeps ties ordered.
            let mut order: Vec<usize> = (0..n).collect();
            order.sort_by(|&a, &b| abundance[b].cmp(&abundance[a]));
            let mut new_id = vec![0u32; n];
            for (rank, &old) in order.iter().enumerate() {
                new_id[old] = rank as u32;
            }
            for t in 0..tokens {
                let c = s.token_class[t];
                if c != SENTINEL {
                    map[t] = new_id[c as usize];
                }
            }
            (map, n)
        }
    }
}

/// The previous in-memory assembly wrote one zero word for an empty class stream (no blocks at all).
fn layout_is_rrr_with_no_classes(enc: &Encoder) -> bool {
    enc.blocks == 0
}

fn write_words(w: &mut impl Write, words: &[u64]) -> Result<()> {
    for &x in words {
        w.write_all(&x.to_le_bytes())?;
    }
    Ok(())
}

type Sections = Vec<(String, u64)>;

fn put_u32(out: &mut impl Write, sections: &mut Sections, name: &str, data: &[u32]) -> Result<()> {
    let bytes = data.len() * 4;
    write_words(out, &[bytes as u64])?;
    for &x in data {
        out.write_all(&x.to_le_bytes())?;
    }
    out.write_all(&vec![0u8; bytes.next_multiple_of(8) - bytes])?;
    sections.push((name.to_string(), bytes as u64));
    Ok(())
}

fn put_words(out: &mut impl Write, sections: &mut Sections, name: &str, data: &[u64]) -> Result<()> {
    write_words(out, &[(data.len() * 8) as u64])?;
    write_words(out, data)?;
    sections.push((name.to_string(), (data.len() * 8) as u64));
    Ok(())
}

fn copy_file(out: &mut impl Write, sections: &mut Sections, name: &str, path: &Path) -> Result<()> {
    let bytes = fs::metadata(path)?.len();
    if bytes % 8 != 0 {
        return err("payload temp file is not word-aligned");
    }
    write_words(out, &[bytes])?;
    std::io::copy(&mut File::open(path)?, out)?;
    sections.push((name.to_string(), bytes));
    Ok(())
}

fn scatter(view: MatrixRef<'_, i8>, offsets: &[u32], map: &[u32], wpc: usize, seg: &mut [u64]) {
    for r in 0..view.rows() {
        let (w, bit) = (r / 64, 1u64 << (r % 64));
        for (f, &v) in view.row(r).iter().enumerate() {
            let id = map[(offsets[f] + v as u32) as usize] as usize;
            seg[id * wpc + w] |= bit;
        }
    }
}

/// Two streaming passes over the input; never holds the whole input or the uncompressed table.
pub fn build(spec: &BuildSpec<'_>) -> Result<BuildReport> {
    check_chunk_rows(spec.chunk_rows)?;
    let counts = validate::bin_counts(spec.counts)?;
    if counts.iter().any(|&c| c > 15) {
        return err("bitmap kNN requires at most 15 bins per feature");
    }
    if spec.classes == 0 {
        return err("classes must be positive");
    }
    let features = counts.len();
    let offsets = validate::feature_offsets(&counts);
    let tokens = offsets[features] as usize;
    let mut report = BuildReport { features, tokens, ..Default::default() };

    // Pass 1: token occurrence counts, label checks, and (Classes) the exact partition, chunk by chunk.
    let t0 = Instant::now();
    let mut token_count = vec![0u64; tokens];
    let mut summary: Option<PartitionSummary> = None;
    let rows = for_each_chunk(spec.reference, spec.labels, features, spec.chunk_rows, |_, view, y| {
        if !validate::reference(view, &counts, "reference bins out of range")? {
            return err("bitmap kNN requires complete references");
        }
        if y.iter().any(|&c| c < 0 || c as usize >= spec.classes) {
            return err("label outside 0..classes");
        }
        for r in 0..view.rows() {
            for (f, &v) in view.row(r).iter().enumerate() {
                token_count[(offsets[f] + v as u32) as usize] += 1;
            }
        }
        if spec.grouping != Grouping::Tokens {
            let s = refine_partition_word(view, &offsets, 64)?;
            summary = Some(match summary.take() {
                None => s,
                Some(acc) => merge_summaries(&acc, &s)?,
            });
        }
        Ok(())
    })?;
    report.pass1_ns = t0.elapsed().as_nanos();
    let (map, groups) = group_map(spec.grouping, &token_count, summary.as_ref());
    drop(summary);
    let wpc = spec.chunk_rows / 64;
    let chunks = rows.div_ceil(spec.chunk_rows).max(1);
    let words_total = chunks * wpc;
    report.rows = rows;
    report.groups = groups;
    report.chunks = chunks;
    report.plain_payload_bytes = (groups * chunks * wpc * 8) as u64;

    // Pass 2: per chunk, scatter rows into per-group chunk bitmaps, then emit (chunk, group) segments.
    let t1 = Instant::now();
    let tmp = |suffix: &str| -> PathBuf { PathBuf::from(format!("{}.{suffix}.tmp", spec.out.display())) };
    let mut class_masks = vec![0u64; spec.classes * words_total];
    let mut seg = vec![0u64; groups * wpc];
    let mut payload = BufWriter::with_capacity(1 << 16, File::create(tmp("payload"))?);
    let mut rrr_offsets = BufWriter::with_capacity(1 << 16, File::create(tmp("offsets"))?);
    let mut rrr_classes = BufWriter::with_capacity(1 << 16, File::create(tmp("classes"))?);
    let mut rrr_samples = BufWriter::with_capacity(1 << 16, File::create(tmp("samples"))?);
    let mut enc = Encoder::default();
    let mut chunk_index = 0;
    for_each_chunk(spec.reference, spec.labels, features, spec.chunk_rows, |start, view, y| {
        seg.fill(0);
        scatter(view, &offsets, &map, wpc, &mut seg);
        let base = start / 64;
        for (r, &c) in y.iter().enumerate() {
            class_masks[c as usize * words_total + base + r / 64] |= 1u64 << (r % 64);
        }
        for g in 0..groups {
            let words = &seg[g * wpc..(g + 1) * wpc];
            match spec.layout {
                Layout::Plain => write_words(&mut payload, words)?,
                Layout::Rrr => enc.push_bits(words, spec.chunk_rows),
            }
        }
        if spec.layout == Layout::Rrr {
            // Stream every RRR array to disk per chunk: memory stays one chunk, not the whole table.
            write_words(&mut rrr_offsets, &enc.offsets.drain_full_words())?;
            write_words(&mut rrr_classes, &enc.classes.drain_full_words())?;
            write_words(&mut rrr_samples, &enc.samples)?;
            enc.samples.clear();
        }
        chunk_index += 1;
        Ok(())
    })?;
    debug_assert_eq!(chunk_index, chunks.min(rows.div_ceil(spec.chunk_rows)));
    if rows == 0 {
        // An empty reference still has one (empty) chunk so that every array is well defined.
        for _ in 0..groups {
            match spec.layout {
                Layout::Plain => write_words(&mut payload, &vec![0u64; wpc])?,
                Layout::Rrr => enc.push_bits(&vec![0u64; wpc], spec.chunk_rows),
            }
        }
    }
    write_words(&mut rrr_offsets, &enc.offsets.drain_full_words())?;
    write_words(&mut rrr_offsets, &enc.offsets.words)?; // partial last word
    write_words(&mut rrr_classes, &enc.classes.drain_full_words())?;
    write_words(&mut rrr_classes, &enc.classes.words)?;
    if layout_is_rrr_with_no_classes(&enc) {
        write_words(&mut rrr_classes, &[0])?; // keep the section nonempty, as before
    }
    write_words(&mut rrr_samples, &enc.samples)?;
    payload.flush()?;
    rrr_offsets.flush()?;
    rrr_classes.flush()?;
    rrr_samples.flush()?;
    drop((payload, rrr_offsets, rrr_classes, rrr_samples, seg));
    report.blocks = enc.blocks;
    report.pass2_ns = t1.elapsed().as_nanos();

    // Assemble: header, then length-prefixed sections, each 8-byte aligned.
    let t2 = Instant::now();
    let mut out = BufWriter::with_capacity(1 << 16, File::create(spec.out)?);
    let header = [
        MAGIC, VERSION, spec.layout as u64, spec.grouping as u64, rows as u64, features as u64, spec.classes as u64,
        groups as u64, spec.chunk_rows as u64, chunks as u64, tokens as u64, enc.blocks, words_total as u64, 0,
    ];
    write_words(&mut out, &header)?;
    let mut sections = Vec::new();
    put_u32(&mut out, &mut sections, "counts", &counts)?;
    put_u32(&mut out, &mut sections, "feature_offsets", &offsets)?;
    put_u32(&mut out, &mut sections, "token_to_group", &map)?;
    put_words(&mut out, &mut sections, "class_masks", &class_masks)?;
    match spec.layout {
        Layout::Plain => copy_file(&mut out, &mut sections, "payload", &tmp("payload"))?,
        Layout::Rrr => {
            copy_file(&mut out, &mut sections, "rrr_classes", &tmp("classes"))?;
            copy_file(&mut out, &mut sections, "rrr_offsets", &tmp("offsets"))?;
            copy_file(&mut out, &mut sections, "rrr_samples", &tmp("samples"))?;
        }
    }
    out.flush()?;
    drop(out);
    for suffix in ["payload", "offsets", "classes", "samples"] {
        let _ = fs::remove_file(tmp(suffix));
    }
    report.sections = sections;
    report.payload_bytes = report.sections.iter().filter(|(n, _)| n == "payload" || n.starts_with("rrr_")).map(|(_, b)| *b).sum();
    report.file_bytes = fs::metadata(spec.out)?.len();
    report.assemble_ns = t2.elapsed().as_nanos();
    Ok(report)
}

// ------------------------------------------------------------------------------------- loading

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// Model A: the whole file is read into the heap (compressed table resident, decoded on demand).
    Heap,
    /// Model B: the file is memory-mapped read-only; only touched pages become resident (page cache).
    Mmap,
}

#[cfg(unix)]
mod sys {
    use std::ffi::c_void;
    unsafe extern "C" {
        pub fn mmap(addr: *mut c_void, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut c_void;
        pub fn munmap(addr: *mut c_void, len: usize) -> i32;
    }
    pub const PROT_READ: i32 = 1;
    pub const MAP_PRIVATE: i32 = 2;
}

enum Backing {
    Heap(Vec<u64>),
    #[cfg(unix)]
    Map { ptr: *const u64, words: usize, bytes: usize },
}

impl Backing {
    fn words(&self) -> &[u64] {
        match self {
            Backing::Heap(v) => v,
            #[cfg(unix)]
            Backing::Map { ptr, words, .. } => unsafe { std::slice::from_raw_parts(*ptr, *words) },
        }
    }
}

impl Drop for Backing {
    fn drop(&mut self) {
        #[cfg(unix)]
        if let Backing::Map { ptr, bytes, .. } = self {
            unsafe { sys::munmap(*ptr as *mut _, *bytes) };
        }
    }
}

pub struct IndexFile {
    backing: Backing,
    pub layout: Layout,
    pub grouping: Grouping,
    pub rows: usize,
    pub features: usize,
    pub classes: usize,
    pub groups: usize,
    pub chunk_rows: usize,
    pub chunks: usize,
    pub tokens: usize,
    pub blocks: u64,
    pub words_total: usize,
    pub file_bytes: usize,
    /// `(name, first word, bytes)` of every section.
    pub sections: Vec<(String, usize, usize)>,
}

impl IndexFile {
    pub fn open(path: impl AsRef<Path>, mode: Mode) -> Result<Self> {
        let path = path.as_ref();
        let bytes = fs::metadata(path)?.len() as usize;
        if bytes % 8 != 0 || bytes < HEADER_WORDS * 8 {
            return err("not an index file");
        }
        let backing = match mode {
            Mode::Heap => {
                let mut v = vec![0u64; bytes / 8];
                let raw = unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, bytes) };
                File::open(path)?.read_exact(raw)?;
                Backing::Heap(v)
            }
            #[cfg(unix)]
            Mode::Mmap => {
                use std::os::unix::io::AsRawFd;
                let file = File::open(path)?;
                let p = unsafe { sys::mmap(std::ptr::null_mut(), bytes, sys::PROT_READ, sys::MAP_PRIVATE, file.as_raw_fd(), 0) };
                if p as isize == -1 || p.is_null() {
                    return err(format!("mmap failed for {}", path.display()));
                }
                Backing::Map { ptr: p as *const u64, words: bytes / 8, bytes }
            }
            #[cfg(not(unix))]
            Mode::Mmap => return err("mmap mode needs a Unix platform"),
        };
        let w = backing.words();
        if w[0] != MAGIC || w[1] != VERSION {
            return err("bad index magic or version");
        }
        let layout = match w[2] {
            0 => Layout::Plain,
            1 => Layout::Rrr,
            _ => return err("bad layout"),
        };
        let grouping = match w[3] {
            0 => Grouping::Tokens,
            1 => Grouping::Classes,
            2 => Grouping::ClassesCanonical,
            _ => return err("bad grouping"),
        };
        let mut sections = Vec::new();
        let mut at = HEADER_WORDS;
        while at < w.len() {
            let len = w[at] as usize;
            let name = ["counts", "feature_offsets", "token_to_group", "class_masks", "payload_or_rrr_classes",
                        "rrr_offsets", "rrr_samples"].get(sections.len()).copied().unwrap_or("extra");
            sections.push((name.to_string(), at + 1, len));
            at += 1 + len.div_ceil(8);
        }
        if at != w.len() {
            return err("truncated index file");
        }
        let expected = if layout == Layout::Plain { 5 } else { 7 };
        if sections.len() != expected {
            return err("unexpected section count");
        }
        if layout == Layout::Plain {
            sections[4].0 = "payload".into();
        } else {
            sections[4].0 = "rrr_classes".into();
        }
        Ok(Self {
            layout, grouping, rows: w[4] as usize, features: w[5] as usize, classes: w[6] as usize,
            groups: w[7] as usize, chunk_rows: w[8] as usize, chunks: w[9] as usize, tokens: w[10] as usize,
            blocks: w[11], words_total: w[12] as usize, file_bytes: bytes, sections, backing,
        })
    }

    fn words_of(&self, i: usize) -> &[u64] {
        let (_, start, bytes) = &self.sections[i];
        &self.backing.words()[*start..*start + bytes.div_ceil(8)]
    }

    fn u32_of(&self, i: usize) -> &[u32] {
        let (_, start, bytes) = &self.sections[i];
        let w = &self.backing.words()[*start..];
        unsafe { std::slice::from_raw_parts(w.as_ptr() as *const u32, bytes / 4) }
    }

    pub fn view(&self) -> IndexView<'_> {
        let payload = match self.layout {
            Layout::Plain => Payload::Plain(self.words_of(4)),
            Layout::Rrr => Payload::Rrr(RrrView {
                classes: self.words_of(4),
                offsets: self.words_of(5),
                samples: self.words_of(6),
                blocks: self.blocks,
            }),
        };
        IndexView {
            counts: self.u32_of(0),
            offsets: self.u32_of(1),
            map: self.u32_of(2),
            class_masks: self.words_of(3),
            payload,
            groups: self.groups,
            classes: self.classes,
            features: self.features,
            chunk_rows: self.chunk_rows,
            chunks: self.chunks,
            words_total: self.words_total,
        }
    }
}

#[derive(Clone, Copy)]
pub enum Payload<'a> {
    Plain(&'a [u64]),
    Rrr(RrrView<'a>),
}

#[derive(Clone, Copy)]
pub struct IndexView<'a> {
    pub counts: &'a [u32],
    pub offsets: &'a [u32],
    pub map: &'a [u32],
    pub class_masks: &'a [u64],
    pub payload: Payload<'a>,
    pub groups: usize,
    pub classes: usize,
    pub features: usize,
    pub chunk_rows: usize,
    pub chunks: usize,
    pub words_total: usize,
}

enum Source<'a> {
    Plain(&'a [u64]),
    Rrr(Cursor<'a>),
}

impl<'a> IndexView<'a> {
    fn wpc(&self) -> usize {
        self.chunk_rows / 64
    }

    fn segment(&self, chunk: usize, group: usize) -> Source<'a> {
        let seg = chunk * self.groups + group;
        match self.payload {
            Payload::Plain(p) => Source::Plain(&p[seg * self.wpc()..(seg + 1) * self.wpc()]),
            Payload::Rrr(v) => Source::Rrr(v.cursor((seg * (self.chunk_rows / BLOCK)) as u64)),
        }
    }

    /// The decoded words of one (chunk, group) segment (verification and decode benchmarks).
    pub fn segment_words(&self, chunk: usize, group: usize, out: &mut Vec<u64>) {
        out.clear();
        match self.segment(chunk, group) {
            Source::Plain(p) => out.extend_from_slice(p),
            Source::Rrr(mut c) => out.extend((0..self.wpc()).map(|_| c.next_word())),
        }
    }

    /// k-aware class-by-distance histogram; identical to `BitmapKnnIndex::histogram_kstop` cells.
    /// Queries are answered one at a time (`batch = 1`: the smallest working memory).
    pub fn histogram_kstop<T: Bin>(&self, queries: MatrixRef<'_, T>, configs: &[(i64, i64)], levels: Option<&mut u64>) -> Result<Histogram> {
        self.histogram_kstop_batched(queries, configs, levels, 1)
    }

    /// Bytes of query working memory for a batch size: per-query counter planes plus one decoded chunk of
    /// every group (RRR only). Independent of the number of reference rows only through `chunks`.
    pub fn working_bytes(&self, batch: usize) -> usize {
        let planes = self.chunks * (self.wpc() / LANES) * planes_for(self.features) * LANES * 8;
        let chunk = if matches!(self.payload, Payload::Rrr(_)) { self.groups * self.wpc() * 8 } else { 0 };
        batch.max(1) * planes + chunk
    }

    /// As [`Self::histogram_kstop`], but `batch` queries share block-level decompression: for each row chunk,
    /// every group touched by any query of the batch is decoded once into a bounded chunk buffer, then each
    /// query's counter planes for that chunk are accumulated from it. Results do not depend on `batch`.
    pub fn histogram_kstop_batched<T: Bin>(
        &self,
        queries: MatrixRef<'_, T>,
        configs: &[(i64, i64)],
        levels: Option<&mut u64>,
        batch: usize,
    ) -> Result<Histogram> {
        if configs.is_empty() || configs.iter().any(|&(k, _)| k <= 0 || k > u32::MAX as i64) {
            return err("expected configurations with positive uint32 k");
        }
        validate::query_matrix(queries, self.features)?;
        let batch = batch.max(1);
        let features = self.features as i64;
        let cfg: Vec<(u64, i64)> = configs.iter().map(|&(k, r)| (k as u64, r.clamp(-1, features))).collect();
        let radius = cfg.iter().map(|&(_, r)| r).max().unwrap().max(0) as usize;
        let mut result = Histogram::empty(queries.rows(), self.classes, radius, self.features);
        let width = radius + 1;
        let nplanes = planes_for(self.features);
        let stride = nplanes * LANES;
        let wpc = self.wpc();
        let lanes_per_chunk = wpc / LANES;
        let per_query = self.chunks * lanes_per_chunk * stride;
        let mut planes_buf = vec![0u64; batch.min(queries.rows()).max(1) * per_query];
        let is_rrr = matches!(self.payload, Payload::Rrr(_));
        let mut chunk_buf: Vec<u64> = Vec::new();
        let mut slot = vec![usize::MAX; self.groups]; // group -> position in chunk_buf (RRR)
        let mut per_class = vec![0u64; self.classes];
        let mut counter = BlockCounter::new(nplanes);
        let mut evaluated = 0u64;
        // Per query of the batch: valid feature count and (group, multiplicity) list.
        let mut valid_of: Vec<usize> = Vec::with_capacity(batch);
        let mut touched_of: Vec<Vec<(usize, u32)>> = Vec::with_capacity(batch);
        let mut mult = vec![0u32; self.groups];
        let mut union: Vec<usize> = Vec::new();
        for first in (0..queries.rows()).step_by(batch) {
            let last = (first + batch).min(queries.rows());
            valid_of.clear();
            touched_of.clear();
            union.clear();
            for q in first..last {
                let mut valid = 0usize;
                let mut list: Vec<(usize, u32)> = Vec::new();
                for (f, &v) in queries.row(q).iter().enumerate() {
                    let v = v.get();
                    if v < 0 {
                        continue;
                    }
                    valid += 1;
                    if v < self.counts[f] as i64 {
                        let id = self.map[(self.offsets[f] + v as u32) as usize];
                        if id != SENTINEL {
                            if mult[id as usize] == 0 {
                                list.push((id as usize, 0));
                            }
                            mult[id as usize] += 1;
                        }
                    }
                }
                for e in list.iter_mut() {
                    e.1 = mult[e.0];
                    mult[e.0] = 0;
                    if slot[e.0] == usize::MAX {
                        slot[e.0] = union.len();
                        union.push(e.0);
                    }
                }
                valid_of.push(valid);
                touched_of.push(list);
            }
            if is_rrr {
                chunk_buf.resize(union.len() * wpc, 0);
            }
            // Pass 1, chunk-major over the batch: decode each needed segment once per chunk.
            for c in 0..self.chunks {
                if let Payload::Rrr(v) = self.payload {
                    for (i, &g) in union.iter().enumerate() {
                        let mut cur = v.cursor(((c * self.groups + g) * (self.chunk_rows / BLOCK)) as u64);
                        for w in &mut chunk_buf[i * wpc..(i + 1) * wpc] {
                            *w = cur.next_word();
                        }
                    }
                }
                for (bi, list) in touched_of.iter().enumerate() {
                    if valid_of[bi] == 0 {
                        continue;
                    }
                    let planes = &mut planes_buf[bi * per_query..(bi + 1) * per_query];
                    for lb in 0..lanes_per_chunk {
                        counter.reset();
                        for &(g, m) in list {
                            let words: &[u64] = match self.payload {
                                Payload::Plain(p) => {
                                    let seg = c * self.groups + g;
                                    &p[seg * wpc..(seg + 1) * wpc]
                                }
                                Payload::Rrr(_) => &chunk_buf[slot[g] * wpc..(slot[g] + 1) * wpc],
                            };
                            let x = load(words, lb * LANES, wpc);
                            for _ in 0..m {
                                counter.add(x);
                            }
                        }
                        let b = c * lanes_per_chunk + lb;
                        let dst = &mut planes[b * stride..(b + 1) * stride];
                        for (j, plane) in counter.finish().iter().enumerate() {
                            dst[j * LANES..(j + 1) * LANES].copy_from_slice(plane);
                        }
                    }
                }
            }
            for &g in &union {
                slot[g] = usize::MAX;
            }
            // Pass 2 per query: distance-major; stop once every configuration's cutoff is known.
            for (bi, &valid) in valid_of.iter().enumerate() {
                if valid == 0 {
                    continue;
                }
                let q = first + bi;
                let planes = &planes_buf[bi * per_query..(bi + 1) * per_query];
                let cells = &mut result.counts[q * self.classes * width..(q + 1) * self.classes * width];
                let mut cum = 0u64;
                for d in 0..=radius.min(valid) {
                    let matches = valid - d;
                    per_class.fill(0);
                    for b in 0..self.chunks * lanes_per_chunk {
                        let src = &planes[b * stride..(b + 1) * stride];
                        let w = b * LANES;
                        for lane in 0..LANES {
                            let mut mask = u64::MAX;
                            for j in 0..nplanes {
                                let plane = src[j * LANES + lane];
                                mask &= if matches & (1 << j) != 0 { plane } else { !plane };
                            }
                            for (cl, n) in per_class.iter_mut().enumerate() {
                                *n += (mask & self.class_masks[cl * self.words_total + w + lane]).count_ones() as u64;
                            }
                        }
                    }
                    for (cl, &n) in per_class.iter().enumerate() {
                        cells[cl * width + d] = n;
                        cum += n;
                    }
                    evaluated += 1;
                    let settled = |&(k, r): &(u64, i64)| r < 0 || d as i64 >= r.min(valid as i64) || cum >= k;
                    if cfg.iter().all(settled) {
                        break;
                    }
                }
            }
        }
        if let Some(levels) = levels {
            *levels += evaluated;
        }
        Ok(result)
    }

    /// Sequential decode of every segment; returns (words decoded, xor checksum).
    pub fn decode_all(&self) -> (u64, u64) {
        let (mut n, mut x) = (0u64, 0u64);
        for c in 0..self.chunks {
            for g in 0..self.groups {
                match self.segment(c, g) {
                    Source::Plain(p) => {
                        for &w in p {
                            x ^= w;
                        }
                        n += p.len() as u64;
                    }
                    Source::Rrr(mut cur) => {
                        for _ in 0..self.wpc() {
                            x ^= cur.next_word();
                        }
                        n += self.wpc() as u64;
                    }
                }
            }
        }
        (n, x)
    }

    /// Mantis-style random access: `count` 64-bit reads at pseudo-random bit positions of the group payload.
    pub fn random_words(&self, count: usize, seed: u64) -> u64 {
        let total_bits = (self.chunks * self.groups * self.chunk_rows) as u64;
        let mut s = seed | 1;
        let mut x = 0u64;
        for _ in 0..count {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let pos = s % total_bits.saturating_sub(64).max(1);
            x ^= match self.payload {
                Payload::Rrr(v) => v.get_word(pos),
                Payload::Plain(p) => {
                    let (w, o) = ((pos / 64) as usize, pos % 64);
                    if o == 0 { p[w] } else { (p[w] >> o) | (p[w + 1] << (64 - o)) }
                }
            };
        }
        x
    }

    /// Streams the input again and checks every decoded segment and class mask against the exact bitmaps.
    /// Returns the number of mismatching words (0 means exact reconstruction and membership).
    pub fn verify_against(&self, reference: &Path, labels: Option<&Path>) -> Result<u64> {
        let wpc = self.wpc();
        let mut expected = vec![0u64; self.groups * wpc];
        let mut decoded = Vec::with_capacity(wpc);
        let mut mismatches = 0u64;
        let mut masks = vec![0u64; self.class_masks.len()];
        let mut chunk = 0;
        for_each_chunk(reference, labels, self.features, self.chunk_rows, |start, view, y| {
            expected.fill(0);
            scatter(view, self.offsets, self.map, wpc, &mut expected);
            for (r, &c) in y.iter().enumerate() {
                masks[c as usize * self.words_total + start / 64 + r / 64] |= 1u64 << (r % 64);
            }
            for g in 0..self.groups {
                self.segment_words(chunk, g, &mut decoded);
                mismatches += decoded.iter().zip(&expected[g * wpc..(g + 1) * wpc]).filter(|(a, b)| a != b).count() as u64;
            }
            chunk += 1;
            Ok(())
        })?;
        mismatches += masks.iter().zip(self.class_masks).filter(|(a, b)| a != b).count() as u64;
        Ok(mismatches)
    }
}

impl std::fmt::Debug for IndexFile {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "IndexFile({:?}, {:?}, rows {}, groups {}, bytes {})", self.layout, self.grouping, self.rows, self.groups, self.file_bytes)
    }
}

// ------------------------------------------------------------------------------------------------
// Exact per-app maxima (offline historical similarity; `experiments/android-historical-similarity`).

/// Bits of the 64 rows starting at `row0` that fall inside `[lo, hi)`.
#[inline(always)]
fn range_word(row0: usize, lo: usize, hi: usize) -> u64 {
    let (a, b) = (lo.max(row0), hi.min(row0 + 64));
    if a >= b {
        0
    } else {
        let n = b - a;
        (if n == 64 { u64::MAX } else { (1u64 << n) - 1 }) << (a - row0)
    }
}

impl<'a> IndexView<'a> {
    /// Exact maximum match count per app, for every query, by exhaustive evaluation of every reference row:
    /// no k-stop or other pruning (a global top-k can miss an app's maximum). Reference rows must be grouped
    /// by app: app `a` is rows `bounds[a]..bounds[a + 1]` (`bounds` is nondecreasing, starts at 0 and ends at
    /// `rows`). Returns `(maxima, valid)`: `maxima[q * apps + a]` is the largest number of features on which
    /// query `q` equals a row of app `a` (0 for an app without rows), and `valid[q]` the query's number of
    /// valid (non-missing) features. The index requires complete references, so every row shares exactly
    /// `valid[q]` valid features with the query and the per-app similarity is `maxima / valid`.
    /// `batch` queries share RRR block decoding; results do not depend on `batch` or on the layout.
    pub fn app_max_batched<T: Bin>(&self, queries: MatrixRef<'_, T>, bounds: &[u64], rows: usize, batch: usize) -> Result<(Vec<u16>, Vec<u16>)> {
        validate::query_matrix(queries, self.features)?;
        if bounds.is_empty() || bounds[0] != 0 || *bounds.last().unwrap() as usize != rows || bounds.windows(2).any(|w| w[0] > w[1]) {
            return err("bounds must be nondecreasing from 0 to the reference row count");
        }
        if rows > self.chunks * self.chunk_rows {
            return err("bounds exceed the index rows");
        }
        let apps = bounds.len() - 1;
        let batch = batch.max(1);
        let nq = queries.rows();
        let wpc = self.wpc();
        let lanes_per_chunk = wpc / LANES;
        let nplanes = planes_for(self.features);
        let is_rrr = matches!(self.payload, Payload::Rrr(_));
        let mut maxima = vec![0u16; nq * apps];
        let mut valid_out = vec![0u16; nq];
        let mut chunk_buf: Vec<u64> = Vec::new();
        let mut slot = vec![usize::MAX; self.groups];
        let mut counter = BlockCounter::new(nplanes);
        let mut touched_of: Vec<Vec<(usize, u32)>> = Vec::with_capacity(batch);
        let mut mult = vec![0u32; self.groups];
        let mut union: Vec<usize> = Vec::new();
        let block_rows = 64 * LANES;
        for first in (0..nq).step_by(batch) {
            let last = (first + batch).min(nq);
            touched_of.clear();
            union.clear();
            for q in first..last {
                let mut valid = 0u16;
                let mut list: Vec<(usize, u32)> = Vec::new();
                for (f, &v) in queries.row(q).iter().enumerate() {
                    let v = v.get();
                    if v < 0 {
                        continue;
                    }
                    valid += 1;
                    if v < self.counts[f] as i64 {
                        let id = self.map[(self.offsets[f] + v as u32) as usize];
                        if id != SENTINEL {
                            if mult[id as usize] == 0 {
                                list.push((id as usize, 0));
                            }
                            mult[id as usize] += 1;
                        }
                    }
                }
                for e in list.iter_mut() {
                    e.1 = mult[e.0];
                    mult[e.0] = 0;
                    if slot[e.0] == usize::MAX {
                        slot[e.0] = union.len();
                        union.push(e.0);
                    }
                }
                valid_out[q] = valid;
                touched_of.push(list);
            }
            if is_rrr {
                chunk_buf.resize(union.len() * wpc, 0);
            }
            // First app overlapping the current block (rows are scanned in order).
            let mut app0 = 0usize;
            for c in 0..self.chunks {
                let chunk_start = c * self.chunk_rows;
                if chunk_start >= rows {
                    break;
                }
                if let Payload::Rrr(v) = self.payload {
                    for (i, &g) in union.iter().enumerate() {
                        let mut cur = v.cursor(((c * self.groups + g) * (self.chunk_rows / BLOCK)) as u64);
                        for w in &mut chunk_buf[i * wpc..(i + 1) * wpc] {
                            *w = cur.next_word();
                        }
                    }
                }
                for lb in 0..lanes_per_chunk {
                    let r0 = chunk_start + lb * block_rows;
                    if r0 >= rows {
                        break;
                    }
                    let r1 = (r0 + block_rows).min(rows);
                    while app0 < apps && bounds[app0 + 1] as usize <= r0 {
                        app0 += 1;
                    }
                    for (bi, list) in touched_of.iter().enumerate() {
                        let q = first + bi;
                        counter.reset();
                        for &(g, m) in list {
                            let words: &[u64] = match self.payload {
                                Payload::Plain(p) => {
                                    let seg = c * self.groups + g;
                                    &p[seg * wpc..(seg + 1) * wpc]
                                }
                                Payload::Rrr(_) => &chunk_buf[slot[g] * wpc..(slot[g] + 1) * wpc],
                            };
                            let x = load(words, lb * LANES, wpc);
                            for _ in 0..m {
                                counter.add(x);
                            }
                        }
                        let planes = counter.finish();
                        let out = &mut maxima[q * apps..(q + 1) * apps];
                        let mut a = app0;
                        while a < apps && (bounds[a] as usize) < r1 {
                            let (lo, hi) = (bounds[a] as usize, bounds[a + 1] as usize);
                            if hi > lo {
                                let mut active = [0u64; LANES];
                                for (i, w) in active.iter_mut().enumerate() {
                                    *w = range_word(r0 + 64 * i, lo, hi);
                                }
                                if active.iter().any(|&w| w != 0) {
                                    let mx = block_max(planes, active) as u16;
                                    if mx > out[a] {
                                        out[a] = mx;
                                    }
                                }
                            }
                            a += 1;
                        }
                    }
                }
            }
            for &g in &union {
                slot[g] = usize::MAX;
            }
        }
        Ok((maxima, valid_out))
    }
}
