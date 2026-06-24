#![allow(dead_code)]
//! LSQB-style (Labelled Subgraph Query Benchmark) labelled subgraph queries
//! over a synthetic LDBC-SNB-projected social graph, run over NodeDB's pgwire
//! protocol.
//!
//! The graph (see `nodedb_bench::snb`) carries 8 node labels — `Person`,
//! `Forum`, `Post`, `Comment`, `Tag`, `TagClass`, `Place`, `Organisation` —
//! and 11 edge types — `KNOWS`, `HAS_MEMBER`, `HAS_MODERATOR`, `CONTAINER_OF`,
//! `HAS_CREATOR`, `REPLY_OF`, `HAS_TAG`, `HAS_TYPE`, `IS_SUBCLASS_OF`,
//! `IS_LOCATED_IN`, `WORK_AT`. It is loaded ONCE in `build()` (thread_local
//! init) and kept alive for all iterations; only the MATCH query is inside
//! `b.iter()`.
//!
//! Each query exercises an LSQB shape: labelled multi-hop, variable-length
//! paths, triangle self-joins, undirected traversal, and chained labelled
//! relationships. Where the natural LSQB output is a count, we count rows
//! client-side via `GraphFixture::query_count` (see Gaps).
//!
//! ## Gaps (honest about engine limitations)
//! - **No server-side aggregation.** NodeDB MATCH has no `count(*)`/`GROUP BY`.
//!   LSQB queries are fundamentally "count the matching subgraphs", so we
//!   `RETURN` the bindings and count the streamed rows client-side via
//!   `query_count`. This includes the network/serialization cost of every
//!   matched row, so absolute numbers are not directly comparable to an
//!   engine that aggregates server-side.
//! - **No edge-type disjunction `[:A|B]`.** q6 (tags on posts OR comments) is
//!   split into two separate MATCH queries and the counts summed client-side.
//! - **No property-field WHERE predicates.** `WHERE a.field = 'x'` is an
//!   executor stub (always true) and is deliberately NOT used. Only
//!   binding-vs-binding node-identity inequality (`WHERE p1 <> p3`) is used,
//!   and never chained with `AND` (multi-predicate AND is unverified).
//! - **q8 grouping is client-side only.** The server returns raw `Tag`
//!   bindings; per-tag grouping / top-k would be done by the caller. Here we
//!   measure the scan+match cost and the total match count.
//!
//! ## Server
//! NodeDB is spawned in `main()` with a pgwire listener on port 6391.
//! Build the binary first: `cargo build --release -p nodedb`.
//! Set `NODEDB_BIN` to override the binary path if needed.

use std::cell::RefCell;

use fluxbench::flux;
use fluxbench::prelude::*;

use nodedb_bench::graph::GraphFixture;
use nodedb_bench::snb::{SnbConfig, SnbGraph, load_snb};

/// Collection name for all LSQB benches.
const COLL: &str = "bench_lsqb";

/// pgwire port for the spawned NodeDB server.
const PGWIRE_PORT: u16 = 6391;

// ── Persistent state (thread_local — created ONCE per bench run) ──────────────

/// Fixture + the loaded graph's anchor, kept alive for the whole bench session.
struct Lsqb {
    g: GraphFixture,
    snb: SnbGraph,
}

/// Build the LSQB state: connect, create collection, load the SNB graph once.
fn build() -> Lsqb {
    let g = GraphFixture::connect(PGWIRE_PORT, COLL);
    g.create_graph_collection();
    let snb = load_snb(&g, &SnbConfig::small());
    Lsqb { g, snb }
}

thread_local! {
    static G: RefCell<Lsqb> = RefCell::new(build());
}

// ── Benchmarks ────────────────────────────────────────────────────────────────

/// q1 — friends-of-friends with anti-self-match (labelled 2-hop).
#[flux::bench(group = "lsqb")]
fn q1_friends_of_friends(b: &mut Bencher) {
    G.with(|cell| {
        let s = cell.borrow();
        b.iter(|| {
            s.g.query_count(
                "MATCH (p1:Person)-[:KNOWS]->(p2:Person)-[:KNOWS]->(p3:Person) \
                 WHERE p1 <> p3 RETURN p1, p3",
            )
        });
    });
}

/// q2 — variable-length KNOWS path (2..3 hops).
#[flux::bench(group = "lsqb")]
fn q2_var_length_path(b: &mut Bencher) {
    G.with(|cell| {
        let s = cell.borrow();
        b.iter(|| {
            s.g.query_count("MATCH (a:Person)-[:KNOWS*2..3]->(b:Person) RETURN a, b")
        });
    });
}

/// q3 — triangle self-join over KNOWS (a→b, b→c, a→c).
#[flux::bench(group = "lsqb")]
fn q3_triangle(b: &mut Bencher) {
    G.with(|cell| {
        let s = cell.borrow();
        b.iter(|| {
            s.g.query_count(
                "MATCH (a:Person)-[:KNOWS]->(b:Person), (b)-[:KNOWS]->(c:Person), \
                 (a)-[:KNOWS]->(c) WHERE a <> c RETURN a, b, c",
            )
        });
    });
}

/// q4 — labelled creator relationship (Comment → Person).
#[flux::bench(group = "lsqb")]
fn q4_comment_creator(b: &mut Bencher) {
    G.with(|cell| {
        let s = cell.borrow();
        b.iter(|| {
            s.g.query_count("MATCH (c:Comment)-[:HAS_CREATOR]->(p:Person) RETURN c, p")
        });
    });
}

/// q5 — forum → post → tag chain (3-label chained relationship).
#[flux::bench(group = "lsqb")]
fn q5_forum_post_tag(b: &mut Bencher) {
    G.with(|cell| {
        let s = cell.borrow();
        b.iter(|| {
            s.g.query_count(
                "MATCH (f:Forum)-[:CONTAINER_OF]->(po:Post)-[:HAS_TAG]->(t:Tag) \
                 RETURN f, po, t",
            )
        });
    });
}

/// q6 — edge-type disjunction worked around: tags on posts OR comments.
///
/// NodeDB has no `[:HAS_TAG|...]` form, and disjunction over the *source label*
/// would need `(Post|Comment)`. We run the two labelled MATCH queries and sum
/// the counts client-side — this is the `[:A|B]` workaround documented above.
#[flux::bench(group = "lsqb")]
fn q6_tag_disjunction(b: &mut Bencher) {
    G.with(|cell| {
        let s = cell.borrow();
        b.iter(|| {
            let posts =
                s.g.query_count("MATCH (po:Post)-[:HAS_TAG]->(t:Tag) RETURN po, t");
            let comments =
                s.g.query_count("MATCH (cm:Comment)-[:HAS_TAG]->(t:Tag) RETURN cm, t");
            posts + comments
        });
    });
}

/// q7 — undirected KNOWS traversal.
#[flux::bench(group = "lsqb")]
fn q7_undirected_knows(b: &mut Bencher) {
    G.with(|cell| {
        let s = cell.borrow();
        b.iter(|| {
            s.g.query_count("MATCH (a:Person)-[:KNOWS]-(b:Person) RETURN a, b")
        });
    });
}

/// q8 — client-side aggregation: raw Tag bindings for posts.
///
/// The server returns one row per (Post, Tag) match; per-tag grouping / top-k
/// is the caller's job. Here we measure the scan+match cost and the total
/// number of matches.
#[flux::bench(group = "lsqb")]
fn q8_tag_scan(b: &mut Bencher) {
    G.with(|cell| {
        let s = cell.borrow();
        b.iter(|| {
            s.g.query_count("MATCH (m:Post)-[:HAS_TAG]->(t:Tag) RETURN t")
        });
    });
}

/// q9 — ordered + bounded output (LIMIT caps the row count; measure latency).
#[flux::bench(group = "lsqb")]
fn q9_ordered_limit(b: &mut Bencher) {
    G.with(|cell| {
        let s = cell.borrow();
        b.iter(|| {
            s.g.exec("MATCH (p:Person)-[:KNOWS]->(q:Person) RETURN p, q ORDER BY p LIMIT 100");
        });
    });
}

// ── Main ──────────────────────────────────────────────────────────────────────

fn main() {
    // Spawn NodeDB with a pgwire listener. The _server handle lives for the
    // duration of main() and kills the process on drop. spawn_pgwire panics if
    // the port is in use or the binary is missing; the returned Option is None
    // only on an OS-level spawn error — treat that as fatal.
    let _server = nodedb_bench::server::ManagedServer::spawn_pgwire(PGWIRE_PORT)
        .expect("failed to spawn NodeDB binary — set NODEDB_BIN or build with `cargo build --release -p nodedb`");

    fluxbench::run().unwrap();
}
