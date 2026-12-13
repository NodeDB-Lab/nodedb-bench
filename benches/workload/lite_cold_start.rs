//! Cold-start workload benchmark for nodedb-lite.
//!
//! Migrated from `nodedb-lite/tests/e2e.rs::e2e_cold_start_timing`, which was
//! a `#[tokio::test]` asserting `elapsed < 500ms`. Wall-clock asserts inside
//! tests are flaky and don't belong in the test suite.
//!
//! Workload: write 1k 64-dim vectors + 10k graph edges, flush, drop. Then
//! measure the cost of reopening the pagedb-backed store and rehydrating all
//! engines.

use std::cell::RefCell;
use std::hint::black_box;
use std::path::PathBuf;

use fluxbench::flux;
use fluxbench::prelude::*;

use nodedb_lite::Encryption;
use nodedb_lite::NodeDbLite;
use nodedb_lite::PagedbStorageDefault;
use nodedb_types::document::Document;
use nodedb_types::id::NodeId;

/// Build a populated database file once, then measure repeated cold opens
/// against that same on-disk file.
fn populate_once(path: &std::path::Path) {
    let rt = tokio::runtime::Runtime::new().unwrap();
    let storage = rt
        .block_on(PagedbStorageDefault::open(path, Encryption::Plaintext))
        .unwrap();
    let db = rt.block_on(NodeDbLite::open(storage)).unwrap();

    let dim = 64usize;
    let vectors: Vec<(String, Vec<f32>)> = (0..1000)
        .map(|i: usize| {
            let emb: Vec<f32> = (0..dim).map(|d| ((i * dim + d) as f32) * 0.001).collect();
            (format!("v{i}"), emb)
        })
        .collect();
    let refs: Vec<(&str, &[f32])> = vectors
        .iter()
        .map(|(id, e)| (id.as_str(), e.as_slice()))
        .collect();
    rt.block_on(db.batch_vector_insert("vecs", &refs)).unwrap();

    let mut edges: Vec<(String, String, &str)> = Vec::with_capacity(10_000);
    for i in 0..1000 {
        for j in 1..=10 {
            edges.push((format!("n{i}"), format!("n{}", (i + j) % 1000), "E"));
        }
    }
    let erefs: Vec<(NodeId, NodeId, &str, Option<Document>)> = edges
        .iter()
        .map(|(s, d, l)| {
            (
                NodeId::from_validated(s.clone()),
                NodeId::from_validated(d.clone()),
                *l,
                None,
            )
        })
        .collect();
    rt.block_on(db.batch_graph_insert_edges("bench", &erefs))
        .unwrap();

    rt.block_on(db.flush()).unwrap();
}

struct ColdStartState {
    _dir: tempfile::TempDir,
    path: PathBuf,
    rt: tokio::runtime::Runtime,
}

impl ColdStartState {
    fn new() -> Self {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("coldstart.pagedb");
        populate_once(&path);
        let rt = tokio::runtime::Runtime::new().unwrap();
        Self {
            _dir: dir,
            path,
            rt,
        }
    }
}

thread_local! {
    static STATE: RefCell<Option<ColdStartState>> = const { RefCell::new(None) };
}

#[flux::bench(group = "lite_cold_start", severity = "warning", budget = "500ms")]
fn lite_cold_start_1k_vec_10k_edges(b: &mut Bencher) {
    STATE.with(|cell| {
        let mut guard = cell.borrow_mut();
        let s = guard.get_or_insert_with(ColdStartState::new);
        b.iter(|| {
            let storage =
                s.rt.block_on(PagedbStorageDefault::open(&s.path, Encryption::Plaintext))
                    .unwrap();
            let db = s.rt.block_on(NodeDbLite::open(storage)).unwrap();
            black_box(db)
        });
    });
}

fn main() {
    if let Err(e) = fluxbench::run() {
        eprintln!("Error: {e}");
        std::process::exit(1);
    }
}
