//! Lite vector engine benchmarks: HNSW build + search at realistic scale.
//!
//! Migrated from `nodedb-lite/tests/{e2e,integration}.rs` where the same
//! workloads were sitting as `#[tokio::test]`s and crashing default
//! `cargo nextest run` on multi-core machines (HNSW with default
//! `ef_construction=200, m=16` is expensive in debug, and many nextest
//! workers running it in parallel saturated CPU/memory).
//!
//! Workloads:
//!   * `lite_vector_build_1k_384d` — build HNSW over 1000 × 384-dim vectors.
//!   * `lite_vector_search_1k_32d` — top-5 search latency over 1k × 32-dim.

use std::cell::RefCell;
use std::hint::black_box;

use fluxbench::flux;
use fluxbench::prelude::*;
use nodedb_client::NodeDb;

// ── Persistent state ────────────────────────────────────────────────────────

struct LiteVec384 {
    rt: tokio::runtime::Runtime,
    vectors: Vec<(String, Vec<f32>)>,
}

impl LiteVec384 {
    fn new() -> Self {
        let rt = tokio::runtime::Runtime::new().unwrap();
        let dim = 384usize;
        let vectors: Vec<(String, Vec<f32>)> = (0..1000)
            .map(|i: usize| {
                let emb: Vec<f32> = (0..dim).map(|d| ((i * dim + d) as f32).sin()).collect();
                (format!("v{i}"), emb)
            })
            .collect();
        Self { rt, vectors }
    }
}

struct LiteVecSearch32 {
    _rt: tokio::runtime::Runtime,
    db: std::sync::Arc<nodedb_lite::NodeDbLite<nodedb_lite::PagedbStorageMem>>,
    query: Vec<f32>,
}

impl LiteVecSearch32 {
    fn new() -> Self {
        let rt = tokio::runtime::Runtime::new().unwrap();
        let storage = rt
            .block_on(nodedb_lite::PagedbStorageMem::open_in_memory())
            .unwrap();
        let db = rt.block_on(nodedb_lite::NodeDbLite::open(storage)).unwrap();
        let dim = 32usize;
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
        let query: Vec<f32> = (0..dim).map(|d| (d as f32) * 0.01).collect();
        Self { _rt: rt, db, query }
    }
}

thread_local! {
    static LITE_VEC_384: RefCell<LiteVec384> = RefCell::new(LiteVec384::new());
    static LITE_VEC_SEARCH_32: RefCell<LiteVecSearch32> = RefCell::new(LiteVecSearch32::new());
}

// ── Benchmarks ──────────────────────────────────────────────────────────────

/// HNSW build: insert 1000 × 384-dim vectors in one batch.
///
/// Uses `iter_with_setup` because each iteration must start with a fresh
/// engine — repeating insert into the same HNSW would not measure build
/// cost, it would measure rebuild-vs-already-present. The vectors come
/// from the thread_local persistent state (built once), so only the DB
/// open is per-iteration.
#[flux::bench(group = "lite_vector_build", severity = "warning")]
fn lite_vector_build_1k_384d(b: &mut Bencher) {
    LITE_VEC_384.with(|cell| {
        let s = cell.borrow();
        let refs: Vec<(&str, &[f32])> = s
            .vectors
            .iter()
            .map(|(id, e)| (id.as_str(), e.as_slice()))
            .collect();
        b.iter_with_setup(
            || {
                let storage =
                    s.rt.block_on(nodedb_lite::PagedbStorageMem::open_in_memory())
                        .unwrap();
                s.rt.block_on(nodedb_lite::NodeDbLite::open(storage))
                    .unwrap()
            },
            |db| {
                s.rt.block_on(db.batch_vector_insert("kb", &refs)).unwrap();
                black_box(());
            },
        );
    });
}

/// HNSW top-5 search latency over a pre-built 1k × 32-dim index.
#[flux::bench(group = "lite_vector_search", severity = "warning")]
fn lite_vector_search_1k_32d(b: &mut Bencher) {
    LITE_VEC_SEARCH_32.with(|cell| {
        let s = cell.borrow();
        b.iter_async(|| async {
            let r =
                s.db.vector_search("vecs", &s.query, 5, None, None)
                    .await
                    .unwrap();
            black_box(r)
        });
    });
}

fn main() {
    if let Err(e) = fluxbench::run() {
        eprintln!("Error: {e}");
        std::process::exit(1);
    }
}
