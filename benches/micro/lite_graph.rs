//! Lite graph engine benchmarks: edge insert + BFS at realistic scale.
//!
//! Migrated from `nodedb-lite/tests/{e2e,integration}.rs::*_10k_*` and
//! `benchmark_graph_bfs_10k_edges`. The same workloads were sitting as
//! `#[tokio::test]`s and crashing default `cargo nextest run`.

use std::cell::RefCell;
use std::hint::black_box;

use fluxbench::flux;
use fluxbench::prelude::*;
use nodedb_client::NodeDbGraph;
use nodedb_types::document::Document;
use nodedb_types::graph::Direction;
use nodedb_types::id::NodeId;

// ── Persistent state ────────────────────────────────────────────────────────

struct LiteGraph10k {
    rt: tokio::runtime::Runtime,
    _db: std::sync::Arc<nodedb_lite::NodeDbLite<nodedb_lite::PagedbStorageMem>>,
    edges: Vec<(String, String, &'static str)>,
}

impl LiteGraph10k {
    fn new() -> Self {
        let rt = tokio::runtime::Runtime::new().unwrap();
        let storage = rt
            .block_on(nodedb_lite::PagedbStorageMem::open_in_memory())
            .unwrap();
        let db = rt.block_on(nodedb_lite::NodeDbLite::open(storage)).unwrap();
        // 2000 nodes × 5 edges each = 10k edges, sparse enough that 2-hop BFS
        // doesn't visit the entire graph.
        let mut edges: Vec<(String, String, &'static str)> = Vec::with_capacity(10_000);
        for i in 0..2000 {
            for j in 1..=5 {
                let dst = (i + j * 7) % 2000;
                edges.push((format!("n{i}"), format!("n{dst}"), "E"));
            }
        }
        Self { rt, _db: db, edges }
    }
}

struct LiteGraphBfs10k {
    _rt: tokio::runtime::Runtime,
    db: std::sync::Arc<nodedb_lite::NodeDbLite<nodedb_lite::PagedbStorageMem>>,
    start: NodeId,
}

impl LiteGraphBfs10k {
    fn new() -> Self {
        let rt = tokio::runtime::Runtime::new().unwrap();
        let storage = rt
            .block_on(nodedb_lite::PagedbStorageMem::open_in_memory())
            .unwrap();
        let db = rt.block_on(nodedb_lite::NodeDbLite::open(storage)).unwrap();
        let mut edges: Vec<(String, String, &str)> = Vec::with_capacity(10_000);
        for i in 0..2000 {
            for j in 1..=5 {
                let dst = (i + j * 7) % 2000;
                edges.push((format!("n{i}"), format!("n{dst}"), "E"));
            }
        }
        let refs: Vec<(NodeId, NodeId, &str, Option<Document>)> = edges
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
        rt.block_on(db.batch_graph_insert_edges("bench", &refs))
            .unwrap();
        db.compact_graph().unwrap();
        Self {
            _rt: rt,
            db,
            start: NodeId::try_new("n0").unwrap(),
        }
    }
}

thread_local! {
    static LITE_GRAPH_BUILD: RefCell<LiteGraph10k> = RefCell::new(LiteGraph10k::new());
    static LITE_GRAPH_BFS: RefCell<LiteGraphBfs10k> = RefCell::new(LiteGraphBfs10k::new());
}

// ── Benchmarks ──────────────────────────────────────────────────────────────

/// Batch-insert 10k edges into a fresh graph engine.
#[flux::bench(group = "lite_graph_build", severity = "warning")]
fn lite_graph_insert_10k_edges(b: &mut Bencher) {
    LITE_GRAPH_BUILD.with(|cell| {
        let s = cell.borrow();
        let refs: Vec<(NodeId, NodeId, &str, Option<Document>)> = s
            .edges
            .iter()
            .map(|(src, d, l)| {
                (
                    NodeId::from_validated(src.clone()),
                    NodeId::from_validated(d.clone()),
                    *l,
                    None,
                )
            })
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
                s.rt.block_on(db.batch_graph_insert_edges("bench", &refs))
                    .unwrap();
                db.compact_graph().unwrap();
                black_box(());
            },
        );
    });
}

/// 2-hop BFS latency over a pre-built 10k-edge graph.
#[flux::bench(group = "lite_graph_bfs", severity = "warning")]
fn lite_graph_bfs_2hop_10k(b: &mut Bencher) {
    LITE_GRAPH_BFS.with(|cell| {
        let s = cell.borrow();
        b.iter_async(|| async {
            let sg =
                s.db.graph_traverse("bench", &s.start, 2, Direction::Out, None)
                    .await
                    .unwrap();
            black_box(sg)
        });
    });
}

fn main() {
    if let Err(e) = fluxbench::run() {
        eprintln!("Error: {e}");
        std::process::exit(1);
    }
}
