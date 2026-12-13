//! Graph benchmark helpers: pgwire connection, collection management, and
//! synthetic graph data generators for the Graphalytics-style suite.
//!
//! `GraphFixture` wraps a current-thread Tokio runtime + a `tokio_postgres`
//! client so bench code can call `exec()` from synchronous fluxbench closures.
//! The runtime and client are kept alive for the entire benchmark session via
//! `thread_local!`+`RefCell` — never recreated per iteration.

use tokio::runtime::Runtime;
use tokio_postgres::{Client, NoTls, SimpleQueryMessage};

use crate::server::BENCH_PASSWORD;

/// A live pgwire connection to a NodeDB server, bound to a named collection.
///
/// Keep one instance per `thread_local!` cell; it is intentionally `!Send`
/// (the runtime is current-thread). Bench code calls [`GraphFixture::exec`]
/// from inside `b.iter()`.
pub struct GraphFixture {
    rt: Runtime,
    client: Client,
    pub collection: String,
}

impl GraphFixture {
    /// Connect to a NodeDB server on `127.0.0.1:<pgwire_port>` and bind the
    /// fixture to `collection`. Does NOT create the collection — call
    /// [`create_graph_collection`] explicitly during setup.
    ///
    /// Connection parameters mirror what the NodeDB integration tests use:
    /// `user=nodedb dbname=default` (the defaults the server ships with).
    pub fn connect(pgwire_port: u16, collection: &str) -> Self {
        let rt = Runtime::new().expect("tokio runtime");
        // connect_timeout bounds a hung handshake.
        // Password is BENCH_PASSWORD — must match `NODEDB_SUPERUSER_PASSWORD`
        // set by `ManagedServer::spawn_pgwire`. user=nodedb and dbname=default
        // are the defaults the binary bootstraps on a fresh data dir.
        let conn_str = format!(
            "host=127.0.0.1 port={pgwire_port} user=nodedb password={BENCH_PASSWORD} dbname=default connect_timeout=10"
        );
        let (client, connection) = rt
            .block_on(tokio_postgres::connect(&conn_str, NoTls))
            .unwrap_or_else(|e| {
                let mut chain = format!("{e}");
                let mut src = std::error::Error::source(&e);
                while let Some(s) = src {
                    chain.push_str(&format!("\n  caused by: {s}"));
                    src = s.source();
                }
                panic!("pgwire connect to :{pgwire_port} (user=nodedb db=default): {chain}");
            });

        // Drive the connection in the background on the same runtime.
        rt.spawn(async move {
            if let Err(e) = connection.await {
                eprintln!("graphalytics: pgwire connection error: {e}");
            }
        });

        Self {
            rt,
            client,
            collection: collection.to_string(),
        }
    }

    /// Execute a SQL statement via `simple_query` and discard the result.
    ///
    /// Panics with a clear message on error — bench code (not library code)
    /// may unwrap/expect freely per project guidelines.
    pub fn exec(&self, sql: &str) {
        self.rt
            .block_on(self.client.simple_query(sql))
            .unwrap_or_else(|e| panic!("graphalytics exec failed\n  sql: {sql}\n  err: {e}"));
    }

    /// Create the graph collection. NodeDB uses plain `CREATE COLLECTION`
    /// (no `WITH (engine=...)` is required — graph is an overlay on the
    /// default document_schemaless engine, as the cluster tests confirm).
    pub fn create_graph_collection(&self) {
        self.exec(&format!("CREATE COLLECTION {}", self.collection));
    }

    /// Insert a directed edge using the confirmed `GRAPH INSERT EDGE` syntax.
    pub fn insert_edge(&self, src: &str, dst: &str, edge_type: &str) {
        self.exec(&format!(
            "GRAPH INSERT EDGE IN '{}' FROM '{src}' TO '{dst}' TYPE '{edge_type}'",
            self.collection
        ));
    }

    /// Assign a label to a graph node using the confirmed `GRAPH LABEL` syntax.
    ///
    /// Labels are node-level/global in the graph index — there is NO collection
    /// clause. Both node id and label are single-quoted. Calling this multiple
    /// times for the same node accumulates labels.
    pub fn label(&self, node: &str, label: &str) {
        self.exec(&format!("GRAPH LABEL '{node}' AS '{label}'"));
    }

    /// Run a MATCH query via `simple_query` and return the number of result
    /// rows (client-side row count).
    ///
    /// NodeDB MATCH has no server-side aggregation (no `count(*)`/`GROUP BY`),
    /// so LSQB-style "count the matches" outputs are computed by counting the
    /// `Row(_)` entries the server streams back over pgwire.
    ///
    /// Panics with a clear message on error (mirrors [`exec`]).
    pub fn query_count(&self, sql: &str) -> usize {
        let messages = self
            .rt
            .block_on(self.client.simple_query(sql))
            .unwrap_or_else(|e| panic!("graph query_count failed\n  sql: {sql}\n  err: {e}"));
        messages
            .iter()
            .filter(|m| matches!(m, SimpleQueryMessage::Row(_)))
            .count()
    }

    /// Load a directed ring of `n` nodes: 0→1→2→…→(n-1)→0.
    ///
    /// A ring is strongly connected with uniform out-degree 1 and well-defined
    /// PageRank (1/n each), making it a useful correctness anchor. Nodes are
    /// named `n{i}`. All edges share type `"E"`.
    pub fn load_ring(&self, n: usize) {
        eprintln!("graphalytics: loading ring({n}) into '{}'", self.collection);
        for i in 0..n {
            let dst = (i + 1) % n;
            self.insert_edge(&format!("n{i}"), &format!("n{dst}"), "E");
        }
        eprintln!("graphalytics: ring({n}) loaded");
    }

    /// Load a synthetic power-law graph using a seeded R-MAT-ish generator.
    ///
    /// Parameters follow the LDBC Graphalytics convention:
    /// - `scale`: 2^scale nodes (e.g. 14 → 16 384 nodes)
    /// - `edge_factor`: edges per node on average (e.g. 8 → ~131 072 edges)
    /// - `seed`: deterministic seed for the LCG; same seed always produces the
    ///   same graph
    ///
    /// The generator uses a simple seeded LCG (no external `rand` dependency
    /// beyond the one already in Cargo.toml, which we intentionally avoid
    /// importing here to keep this self-contained). Nodes are named `n{i}`.
    pub fn load_rmat(&self, scale: u32, edge_factor: usize, seed: u64) {
        let n: usize = 1 << scale;
        let edge_count = n * edge_factor;
        eprintln!(
            "graphalytics: loading R-MAT(scale={scale}, n={n}, edges={edge_count}) into '{}'",
            self.collection
        );

        // R-MAT probability quadrants: a=0.57, b=0.19, c=0.19, d=0.05
        // (standard LDBC values). We approximate via integer arithmetic on the
        // LCG output — no floating-point required in the generator loop.
        let mut state = Lcg64::new(seed);
        let mut edges_inserted: usize = 0;

        while edges_inserted < edge_count {
            let (src, dst) = rmat_edge(&mut state, scale);
            if src == dst {
                // Skip self-loops — most graph algorithms are undefined on them.
                continue;
            }
            self.insert_edge(&format!("n{src}"), &format!("n{dst}"), "E");
            edges_inserted += 1;
        }

        eprintln!("graphalytics: R-MAT loaded ({edges_inserted} edges, {n} possible nodes)");
    }
}

// ---------------------------------------------------------------------------
// Minimal seeded LCG — no external dependency
// ---------------------------------------------------------------------------

/// 64-bit LCG with Knuth multiplier. Period 2^64.
///
/// `pub(crate)` so other generators (e.g. `snb.rs`) can reuse it rather than
/// duplicating the RNG.
pub(crate) struct Lcg64 {
    state: u64,
}

impl Lcg64 {
    pub(crate) fn new(seed: u64) -> Self {
        Self {
            state: seed.wrapping_add(1),
        }
    }

    pub(crate) fn next(&mut self) -> u64 {
        // LCG: Xn+1 = a*Xn + c (mod 2^64)
        // Multiplier from Knuth TAOCP vol 2.
        self.state = self
            .state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.state
    }

    /// Return a value in `[0, n)`.
    pub(crate) fn next_below(&mut self, n: u64) -> u64 {
        self.next() % n
    }

    /// Return a value in `[0, 1_000_000)` as a proxy for probability [0, 1).
    fn next_prob(&mut self) -> u64 {
        self.next() % 1_000_000
    }
}

/// Generate one R-MAT edge (src, dst) for a graph with 2^scale nodes.
///
/// Quadrant probabilities (×1_000_000):
///   a = 570_000  (top-left)
///   b = 190_000  (top-right)
///   c = 190_000  (bottom-left)
///   d =  50_000  (bottom-right)
fn rmat_edge(rng: &mut Lcg64, scale: u32) -> (usize, usize) {
    let mut src: usize = 0;
    let mut dst: usize = 0;
    let mut step = 1usize << (scale - 1);

    for _ in 0..scale {
        let p = rng.next_prob();
        if p < 570_000 {
            // top-left: src, dst unchanged
        } else if p < 760_000 {
            // top-right: dst += step
            dst += step;
        } else if p < 950_000 {
            // bottom-left: src += step
            src += step;
        } else {
            // bottom-right: both
            src += step;
            dst += step;
        }
        // Add a small perturbation (±1 bit) to break perfect symmetry.
        if rng.next_below(2) == 0 {
            src ^= rng.next_below(step.max(1) as u64) as usize;
        }
        step >>= 1;
    }

    let n = 1usize << scale;
    (src % n, dst % n)
}
