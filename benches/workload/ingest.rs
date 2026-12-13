#![allow(dead_code)]
//! Sustained ingest benchmarks: Origin vs SQLite.
//!
//! Simulates timeseries/logging workloads: high-throughput sequential
//! writes with occasional tail reads. Tests raw write throughput,
//! batched transactions, and mixed append+read patterns.
//!
//! Each iteration inserts 1,000 records to measure sustained throughput
//! rather than single-op latency.

use std::cell::RefCell;
use std::hint::black_box;
use std::sync::atomic::{AtomicU64, Ordering};

use fluxbench::flux;
use fluxbench::prelude::*;
use nodedb_bench::datagen;

const BATCH_SIZE: usize = 1_000;
const DATABASE_ID: u64 = 0;
const TENANT_ID: u64 = 1;

/// Surrogate bound to the row at `index`. Surrogates start at 1.
fn surrogate_for(index: u64) -> nodedb_types::Surrogate {
    nodedb_types::Surrogate::new((index % u64::from(u32::MAX)) as u32 + 1)
}

/// Document storage key for the row at `index`.
fn storage_key_for(index: u64) -> nodedb::engine::document::store::StorageKey {
    nodedb::engine::document::store::StorageKey::for_surrogate(surrogate_for(index))
}

// ===========================================================================
// Origin KV state (in-memory hash table)
// ===========================================================================

struct OriginIngest {
    engine: nodedb::engine::kv::KvEngine,
    now: u64,
    counter: u64,
}

impl OriginIngest {
    fn new() -> Self {
        let now = nodedb::engine::kv::current_ms();
        let engine = nodedb::engine::kv::KvEngine::new(now, 262144, 0.75, 8, 200, 1000, 1024);
        Self {
            engine,
            now,
            counter: 0,
        }
    }
}

// ===========================================================================
// Origin Sparse state (redb B-Tree, disk-backed via tmpdir)
// ===========================================================================

struct SparseIngest {
    sparse: nodedb::engine::sparse::btree::SparseEngine,
    _dir: tempfile::TempDir,
    counter: u64,
}

impl SparseIngest {
    fn new() -> Self {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("ingest.redb");
        let sparse = nodedb::engine::sparse::btree::SparseEngine::open(&path).unwrap();
        Self {
            sparse,
            _dir: dir,
            counter: 0,
        }
    }
}

// ===========================================================================
// SQLite state
// ===========================================================================

struct SqliteIngest {
    conn: rusqlite::Connection,
}

impl SqliteIngest {
    fn new() -> Self {
        let conn = rusqlite::Connection::open_in_memory().unwrap();
        conn.execute_batch(
            "PRAGMA journal_mode=WAL;\
             PRAGMA synchronous=NORMAL;\
             PRAGMA cache_size=-65536;\
             CREATE TABLE metrics (\
                 id INTEGER PRIMARY KEY,\
                 data TEXT NOT NULL\
             );",
        )
        .unwrap();
        Self { conn }
    }
}

thread_local! {
    static ORIGIN: RefCell<OriginIngest> = RefCell::new(OriginIngest::new());
    static SPARSE: RefCell<SparseIngest> = RefCell::new(SparseIngest::new());
    static SQLITE: RefCell<SqliteIngest> = RefCell::new(SqliteIngest::new());
}

// ===========================================================================
// Sequential insert: 1k records, no batching (individual puts)
// ===========================================================================

#[flux::bench(
    group = "ingest_sequential",
    severity = "critical",
    warmup = "3s",
    measurement = "10s"
)]
fn ingest_seq_origin_kv(b: &mut Bencher) {
    ORIGIN.with(|cell| {
        let mut s = cell.borrow_mut();
        let now = s.now;
        b.iter(|| {
            for _ in 0..BATCH_SIZE {
                let key = datagen::kv_key(s.counter);
                let val = datagen::metrics_record(s.counter).to_string();
                let surrogate = surrogate_for(s.counter);
                let _ = s.engine.put(nodedb::engine::kv::KvPutParams {
                    database_id: DATABASE_ID,
                    tenant_id: TENANT_ID,
                    collection: "metrics",
                    key: &key,
                    value: val.as_bytes(),
                    ttl_ms: 0,
                    now_ms: now,
                    surrogate,
                });
                s.counter += 1;
            }
        });
    });
}

#[flux::bench(
    group = "ingest_sequential",
    severity = "critical",
    warmup = "3s",
    measurement = "10s"
)]
fn ingest_seq_origin_sparse(b: &mut Bencher) {
    SPARSE.with(|cell| {
        let mut s = cell.borrow_mut();
        b.iter(|| {
            for _ in 0..BATCH_SIZE {
                let key = storage_key_for(s.counter);
                let val = datagen::metrics_record(s.counter).to_string();
                let sys_from = (s.counter + 1) as i64;
                let _ = s.sparse.put(
                    DATABASE_ID,
                    TENANT_ID,
                    "metrics",
                    &key,
                    val.as_bytes(),
                    sys_from,
                );
                s.counter += 1;
            }
        });
    });
}

#[flux::bench(
    group = "ingest_sequential",
    severity = "critical",
    warmup = "3s",
    measurement = "10s"
)]
fn ingest_seq_sqlite(b: &mut Bencher) {
    SQLITE.with(|cell| {
        let s = cell.borrow();
        static CTR: AtomicU64 = AtomicU64::new(0);
        let mut stmt = s
            .conn
            .prepare_cached("INSERT INTO metrics(id,data) VALUES(?1,?2)")
            .unwrap();
        b.iter(|| {
            for _ in 0..BATCH_SIZE {
                let ctr = CTR.fetch_add(1, Ordering::Relaxed);
                let val = datagen::metrics_record(ctr).to_string();
                let _ = stmt.execute(rusqlite::params![ctr as i64, val]);
            }
        });
    });
}

// ===========================================================================
// Batched insert: 1k records in single transaction
// ===========================================================================

#[flux::bench(
    group = "ingest_batch",
    severity = "critical",
    warmup = "3s",
    measurement = "10s"
)]
fn ingest_batch_origin_sparse(b: &mut Bencher) {
    SPARSE.with(|cell| {
        let mut s = cell.borrow_mut();
        b.iter(|| {
            let docs: Vec<(nodedb::engine::document::store::StorageKey, i64, Vec<u8>)> = (0
                ..BATCH_SIZE)
                .map(|_| {
                    let key = storage_key_for(s.counter);
                    let sys_from = (s.counter + 1) as i64;
                    let val = datagen::metrics_record(s.counter).to_string().into_bytes();
                    s.counter += 1;
                    (key, sys_from, val)
                })
                .collect();
            let txn = s.sparse.begin_write().unwrap();
            for (key, sys_from, val) in &docs {
                let _ = s.sparse.versioned_put_in_txn(
                    &txn,
                    nodedb::engine::sparse::btree_versioned::VersionedPut {
                        database_id: DATABASE_ID,
                        tenant: TENANT_ID,
                        coll: "metrics",
                        doc_id: key,
                        sys_from: *sys_from,
                        valid_from_ms: i64::MIN,
                        valid_until_ms: i64::MAX,
                        body: val,
                    },
                );
            }
            let _ = black_box(txn.commit());
        });
    });
}

#[flux::bench(
    group = "ingest_batch",
    severity = "critical",
    warmup = "3s",
    measurement = "10s"
)]
fn ingest_batch_sqlite(b: &mut Bencher) {
    SQLITE.with(|cell| {
        let s = cell.borrow();
        static CTR: AtomicU64 = AtomicU64::new(10_000_000);
        b.iter(|| {
            let tx = s.conn.unchecked_transaction().unwrap();
            {
                let mut stmt = s
                    .conn
                    .prepare_cached("INSERT INTO metrics(id,data) VALUES(?1,?2)")
                    .unwrap();
                for _ in 0..BATCH_SIZE {
                    let ctr = CTR.fetch_add(1, Ordering::Relaxed);
                    let val = datagen::metrics_record(ctr).to_string();
                    let _ = stmt.execute(rusqlite::params![ctr as i64, val]);
                }
            }
            let _ = black_box(tx.commit());
        });
    });
}

// ===========================================================================
// Mixed: 90% append, 10% read last-N (tail reads)
// ===========================================================================

#[flux::bench(
    group = "ingest_mixed",
    severity = "critical",
    warmup = "3s",
    measurement = "10s"
)]
fn ingest_mixed_origin_kv(b: &mut Bencher) {
    ORIGIN.with(|cell| {
        let mut s = cell.borrow_mut();
        let now = s.now;
        // Pre-populate so reads have data.
        for i in 0..10_000u64 {
            let key = datagen::kv_key(i);
            let val = datagen::metrics_record(i).to_string();
            let _ = s.engine.put(nodedb::engine::kv::KvPutParams {
                database_id: DATABASE_ID,
                tenant_id: TENANT_ID,
                collection: "metrics",
                key: &key,
                value: val.as_bytes(),
                ttl_ms: 0,
                now_ms: now,
                surrogate: surrogate_for(i),
            });
        }
        s.counter = 10_000;

        b.iter(|| {
            for i in 0..OPS_PER_ITER {
                if i % 10 == 0 {
                    // Read a recent key.
                    let read_idx = s.counter.saturating_sub(100 + (i as u64 % 100));
                    let key = datagen::kv_key(read_idx);
                    let _ = black_box(s.engine.get(DATABASE_ID, TENANT_ID, "metrics", &key, now));
                } else {
                    // Append.
                    let key = datagen::kv_key(s.counter);
                    let val = datagen::metrics_record(s.counter).to_string();
                    let surrogate = surrogate_for(s.counter);
                    let _ = s.engine.put(nodedb::engine::kv::KvPutParams {
                        database_id: DATABASE_ID,
                        tenant_id: TENANT_ID,
                        collection: "metrics",
                        key: &key,
                        value: val.as_bytes(),
                        ttl_ms: 0,
                        now_ms: now,
                        surrogate,
                    });
                    s.counter += 1;
                }
            }
        });
    });
}

const OPS_PER_ITER: usize = 100;

#[flux::bench(
    group = "ingest_mixed",
    severity = "critical",
    warmup = "3s",
    measurement = "10s"
)]
fn ingest_mixed_sqlite(b: &mut Bencher) {
    SQLITE.with(|cell| {
        let s = cell.borrow();
        // Pre-populate.
        {
            let tx = s.conn.unchecked_transaction().unwrap();
            let mut stmt = s
                .conn
                .prepare_cached("INSERT OR REPLACE INTO metrics(id,data) VALUES(?1,?2)")
                .unwrap();
            for i in 0..10_000u64 {
                let val = datagen::metrics_record(i).to_string();
                let _ = stmt.execute(rusqlite::params![i as i64, val]);
            }
            tx.commit().unwrap();
        }

        static CTR: AtomicU64 = AtomicU64::new(10_000);
        b.iter(|| {
            for i in 0..OPS_PER_ITER {
                if i % 10 == 0 {
                    let ctr = CTR.load(Ordering::Relaxed);
                    let read_id = ctr.saturating_sub(100 + (i as u64 % 100));
                    let mut stmt = s
                        .conn
                        .prepare_cached("SELECT data FROM metrics WHERE id=?1")
                        .unwrap();
                    let r: rusqlite::Result<String> =
                        stmt.query_row(rusqlite::params![read_id as i64], |row| row.get(0));
                    let _ = black_box(r);
                } else {
                    let ctr = CTR.fetch_add(1, Ordering::Relaxed);
                    let val = datagen::metrics_record(ctr).to_string();
                    let mut stmt = s
                        .conn
                        .prepare_cached("INSERT OR REPLACE INTO metrics(id,data) VALUES(?1,?2)")
                        .unwrap();
                    let _ = stmt.execute(rusqlite::params![ctr as i64, val]);
                }
            }
        });
    });
}

// ===========================================================================
// Verifications
// ===========================================================================

#[flux::verify(
    expr = "ingest_seq_origin_kv < ingest_seq_sqlite",
    severity = "critical"
)]
struct SeqOriginFasterThanSqlite;

#[flux::verify(
    expr = "ingest_batch_origin_sparse < ingest_batch_sqlite",
    severity = "critical"
)]
struct BatchOriginFasterThanSqlite;

// ===========================================================================
// Synthetic speedup metrics
// ===========================================================================

#[flux::synthetic(
    id = "ingest_seq_speedup",
    formula = "ingest_seq_sqlite / ingest_seq_origin_kv",
    unit = "x"
)]
struct IngestSeqSpeedup;

#[flux::synthetic(
    id = "ingest_batch_speedup",
    formula = "ingest_batch_sqlite / ingest_batch_origin_sparse",
    unit = "x"
)]
struct IngestBatchSpeedup;

#[flux::synthetic(
    id = "ingest_mixed_speedup",
    formula = "ingest_mixed_sqlite / ingest_mixed_origin_kv",
    unit = "x"
)]
struct IngestMixedSpeedup;

// ===========================================================================
// Main
// ===========================================================================

fn main() {
    eprintln!("Ingest benchmarks: {BATCH_SIZE} records/iter");
    if let Err(e) = fluxbench::run() {
        eprintln!("Error: {e}");
        std::process::exit(1);
    }
}
