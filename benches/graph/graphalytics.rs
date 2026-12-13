//! LDBC Graphalytics-style graph algorithm benchmarks over NodeDB wire protocol.
//!
//! Algorithms covered (LDBC Graphalytics 5 core algorithms):
//!   - PageRank (PR)         → `GRAPH ALGO PAGERANK ON '...' DAMPING 0.85 ITERATIONS 20`
//!   - Weakly Connected Components (WCC) → `GRAPH ALGO WCC ON '...'`
//!   - Community Detection via Label Propagation (CDLP) → `GRAPH ALGO LABEL_PROPAGATION ON '...' ITERATIONS 10`
//!   - Local Clustering Coefficient (LCC) → `GRAPH ALGO LCC ON '...'`
//!   - Single-Source Shortest Paths (SSSP) → `GRAPH ALGO SSSP ON '...' SOURCE 'n0'`
//!
//! BFS omitted — NodeDB has no `GRAPH ALGO BFS` (only `GRAPH TRAVERSE` subtree);
//! tracked as an engine gap. SSSP covers the shortest-path family.
//!
//! # Synthetic graph
//! R-MAT scale=14 (2^14 = 16 384 possible nodes), edge_factor=8
//! (~131 072 edges), seed=0xdead_beef_cafe_1234. Deterministic — same seed
//! always produces the same graph. Nodes are named `n{i}`.
//!
//! Graph is loaded ONCE in `build()` (thread_local init), then kept alive for
//! all iterations. Only the GRAPH ALGO call is inside `b.iter()`.
//!
//! # Server
//! NodeDB is spawned in `main()` with a pgwire listener on port 6390.
//! Build the binary first: `cargo build --release -p nodedb`.
//! Set `NODEDB_BIN` to override the binary path if needed.

use std::cell::RefCell;

use fluxbench::flux;
use fluxbench::prelude::*;

use nodedb_bench::graph::GraphFixture;

// ── Synthetic graph parameters ───────────────────────────────────────────────

/// LDBC Graphalytics scale parameter: 2^SCALE nodes.
const RMAT_SCALE: u32 = 14;
/// Average out-degree; total edges ≈ 2^SCALE * EDGE_FACTOR.
const RMAT_EDGE_FACTOR: usize = 8;
/// Deterministic seed — never change without updating the comment above.
const RMAT_SEED: u64 = 0xdead_beef_cafe_1234;

/// Collection name for all algo benches.
const COLL: &str = "bench_graphalytics";

/// pgwire port for the spawned NodeDB server.
const PGWIRE_PORT: u16 = 6390;

// ── GRAPH ALGO SQL statements (literal syntax from cluster tests) ─────────────

const SQL_PAGERANK: &str = "GRAPH ALGO PAGERANK ON 'bench_graphalytics' DAMPING 0.85 ITERATIONS 20";

const SQL_WCC: &str = "GRAPH ALGO WCC ON 'bench_graphalytics'";

/// CDLP = Community Detection via Label Propagation.
/// `LABEL_PROPAGATION` is the confirmed keyword alias (see algo.rs resolver).
const SQL_CDLP: &str = "GRAPH ALGO LABEL_PROPAGATION ON 'bench_graphalytics' ITERATIONS 10";

const SQL_LCC: &str = "GRAPH ALGO LCC ON 'bench_graphalytics'";

/// SSSP from node `n0` (always present in the R-MAT graph as it names the first
/// possible vertex). Syntax confirmed in engine_surface_graph.rs test.
const SQL_SSSP: &str = "GRAPH ALGO SSSP ON 'bench_graphalytics' SOURCE 'n0'";

// ── Persistent state (thread_local — created ONCE per bench run) ──────────────

/// Build the GraphFixture: connect, create collection, load R-MAT graph.
/// This runs once per thread (fluxbench uses one thread per bench group).
fn build() -> GraphFixture {
    let g = GraphFixture::connect(PGWIRE_PORT, COLL);
    g.create_graph_collection();
    g.load_rmat(RMAT_SCALE, RMAT_EDGE_FACTOR, RMAT_SEED);
    g
}

thread_local! {
    static G: RefCell<GraphFixture> = RefCell::new(build());
}

// ── Benchmarks ────────────────────────────────────────────────────────────────

/// PageRank — 20 iterations, damping 0.85 (LDBC Graphalytics PR default).
#[flux::bench(group = "graphalytics")]
fn pagerank(b: &mut Bencher) {
    G.with(|cell| {
        let g = cell.borrow();
        b.iter(|| {
            g.exec(SQL_PAGERANK);
        });
    });
}

/// Weakly Connected Components (single-round label contraction).
#[flux::bench(group = "graphalytics")]
fn wcc(b: &mut Bencher) {
    G.with(|cell| {
        let g = cell.borrow();
        b.iter(|| {
            g.exec(SQL_WCC);
        });
    });
}

/// Community Detection via Label Propagation (CDLP) — 10 iterations.
#[flux::bench(group = "graphalytics")]
fn cdlp(b: &mut Bencher) {
    G.with(|cell| {
        let g = cell.borrow();
        b.iter(|| {
            g.exec(SQL_CDLP);
        });
    });
}

/// Local Clustering Coefficient.
#[flux::bench(group = "graphalytics")]
fn lcc(b: &mut Bencher) {
    G.with(|cell| {
        let g = cell.borrow();
        b.iter(|| {
            g.exec(SQL_LCC);
        });
    });
}

/// Single-Source Shortest Paths from node `n0`.
#[flux::bench(group = "graphalytics")]
fn sssp(b: &mut Bencher) {
    G.with(|cell| {
        let g = cell.borrow();
        b.iter(|| {
            g.exec(SQL_SSSP);
        });
    });
}

// ── Main ──────────────────────────────────────────────────────────────────────

fn main() {
    // Spawn NodeDB with a pgwire listener. The _server handle lives for the
    // duration of main() and kills the process on drop.
    //
    // spawn_pgwire panics if the port is already in use (stale listener guard)
    // or if the binary is not found. The returned Option is None only when the
    // binary fails to start at the OS level (spawn error); treat that as fatal.
    let _server = nodedb_bench::server::ManagedServer::spawn_pgwire(PGWIRE_PORT)
        .expect("failed to spawn NodeDB binary — set NODEDB_BIN or build with `cargo build --release -p nodedb`");

    let res = fluxbench::run();
    drop(_server);
    if let Err(e) = res {
        eprintln!("Error: {e}");
        std::process::exit(1);
    }
}
