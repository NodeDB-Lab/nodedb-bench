#![allow(dead_code)]
//! Batch insert benchmarks: Origin vs Lite vs SQLite.
//!
//! Measures throughput of inserting 1,000 documents/records in a single
//! transactional batch. This is the bread-and-butter import/ETL workload.

use std::cell::RefCell;
use std::hint::black_box;

use fluxbench::flux;
use fluxbench::prelude::*;

const BATCH_SIZE: usize = 1_000;
const DATABASE_ID: u64 = 0;
const TENANT_ID: u64 = 1;

/// Surrogate bound to the record at `index`. Surrogates start at 1.
fn surrogate_for(index: usize) -> nodedb_types::Surrogate {
    nodedb_types::Surrogate::new((index % u32::MAX as usize) as u32 + 1)
}

// ===========================================================================
// Persistent state
// ===========================================================================

struct OriginBatch {
    sparse: nodedb::engine::sparse::btree::SparseEngine,
    _dir: tempfile::TempDir,
    round: usize,
}

impl OriginBatch {
    fn new() -> Self {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("batch.redb");
        let sparse = nodedb::engine::sparse::btree::SparseEngine::open(&path).unwrap();
        Self {
            sparse,
            _dir: dir,
            round: 0,
        }
    }
}

struct LiteBatch {
    db: std::sync::Arc<nodedb_lite::NodeDbLite<nodedb_lite::PagedbStorageMem>>,
    rt: tokio::runtime::Runtime,
    round: usize,
}

impl LiteBatch {
    fn new() -> Self {
        let rt = tokio::runtime::Runtime::new().unwrap();
        let storage = rt
            .block_on(nodedb_lite::PagedbStorageMem::open_in_memory())
            .unwrap();
        let db = rt.block_on(nodedb_lite::NodeDbLite::open(storage)).unwrap();
        Self { db, rt, round: 0 }
    }
}

struct SqliteBatch {
    conn: rusqlite::Connection,
    round: usize,
}

impl SqliteBatch {
    fn new() -> Self {
        let conn = rusqlite::Connection::open_in_memory().unwrap();
        conn.execute_batch(
            "PRAGMA journal_mode=WAL;\
             PRAGMA synchronous=NORMAL;\
             CREATE TABLE docs (\
                 id TEXT PRIMARY KEY,\
                 data TEXT NOT NULL\
             );",
        )
        .unwrap();
        Self { conn, round: 0 }
    }
}

thread_local! {
    static ORIGIN_BATCH: RefCell<OriginBatch> = RefCell::new(OriginBatch::new());
    static LITE_BATCH: RefCell<LiteBatch> = RefCell::new(LiteBatch::new());
    static SQLITE_BATCH: RefCell<SqliteBatch> = RefCell::new(SqliteBatch::new());
}

// ===========================================================================
// Batch INSERT (1,000 docs): Origin vs Lite vs SQLite
// ===========================================================================

#[flux::bench(group = "batch_insert", severity = "critical")]
fn origin_batch_insert(b: &mut Bencher) {
    ORIGIN_BATCH.with(|cell| {
        let mut s = cell.borrow_mut();
        let value = [0u8; 64];
        b.iter(|| {
            let base = s.round * BATCH_SIZE;
            let docs: Vec<(nodedb::engine::document::store::StorageKey, &[u8])> = (0..BATCH_SIZE)
                .map(|i| {
                    let key = nodedb::engine::document::store::StorageKey::for_surrogate(
                        surrogate_for(base + i),
                    );
                    (key, value.as_slice())
                })
                .collect();
            let txn = s.sparse.begin_write().unwrap();
            for (i, (key, body)) in docs.iter().enumerate() {
                let _ = s.sparse.versioned_put_in_txn(
                    &txn,
                    nodedb::engine::sparse::btree_versioned::VersionedPut {
                        database_id: DATABASE_ID,
                        tenant: TENANT_ID,
                        coll: "b",
                        doc_id: key,
                        sys_from: (base + i + 1) as i64,
                        valid_from_ms: i64::MIN,
                        valid_until_ms: i64::MAX,
                        body,
                    },
                );
            }
            let _ = black_box(txn.commit());
            s.round += 1;
        });
    });
}

#[flux::bench(group = "batch_insert", severity = "critical")]
fn lite_batch_insert(b: &mut Bencher) {
    LITE_BATCH.with(|cell| {
        let mut s = cell.borrow_mut();
        b.iter(|| {
            let base = s.round * BATCH_SIZE;
            for i in 0..BATCH_SIZE {
                let key = format!("d:{}", base + i);
                let _ = s.rt.block_on(s.db.kv_put("b", &key, &[0u8; 64]));
            }
            s.round += 1;
        });
    });
}

#[flux::bench(group = "batch_insert", severity = "critical")]
fn sqlite_batch_insert(b: &mut Bencher) {
    SQLITE_BATCH.with(|cell| {
        let mut s = cell.borrow_mut();
        b.iter(|| {
            let base = s.round * BATCH_SIZE;
            let tx = s.conn.unchecked_transaction().unwrap();
            {
                let mut stmt = s
                    .conn
                    .prepare_cached("INSERT OR REPLACE INTO docs(id,data) VALUES(?1,?2)")
                    .unwrap();
                for i in 0..BATCH_SIZE {
                    let id = format!("d:{}", base + i);
                    let _ = stmt.execute(rusqlite::params![id, "x".repeat(64)]);
                }
            }
            let _ = black_box(tx.commit());
            s.round += 1;
        });
    });
}

// ===========================================================================
// Batch KV INSERT (1,000 keys, raw bytes): Origin KV vs SQLite
// ===========================================================================

struct OriginKvBatch {
    engine: nodedb::engine::kv::KvEngine,
    now: u64,
    round: usize,
}

impl OriginKvBatch {
    fn new() -> Self {
        let now = nodedb::engine::kv::current_ms();
        let engine = nodedb::engine::kv::KvEngine::new(now, 65536, 0.75, 8, 64, 1000, 1024);
        Self {
            engine,
            now,
            round: 0,
        }
    }
}

struct SqliteKvBatch {
    conn: rusqlite::Connection,
    round: usize,
}

impl SqliteKvBatch {
    fn new() -> Self {
        let conn = rusqlite::Connection::open_in_memory().unwrap();
        conn.execute_batch(
            "PRAGMA journal_mode=WAL;\
             PRAGMA synchronous=NORMAL;\
             CREATE TABLE kv (key BLOB PRIMARY KEY, val BLOB NOT NULL);",
        )
        .unwrap();
        Self { conn, round: 0 }
    }
}

thread_local! {
    static ORIGIN_KV_BATCH: RefCell<OriginKvBatch> = RefCell::new(OriginKvBatch::new());
    static SQLITE_KV_BATCH: RefCell<SqliteKvBatch> = RefCell::new(SqliteKvBatch::new());
}

#[flux::bench(group = "batch_kv_insert", severity = "critical")]
fn origin_kv_batch_insert(b: &mut Bencher) {
    ORIGIN_KV_BATCH.with(|cell| {
        let mut s = cell.borrow_mut();
        let now = s.now;
        let value = [0u8; 64];
        b.iter(|| {
            let base = s.round * BATCH_SIZE;
            for i in 0..BATCH_SIZE {
                let key = (base + i).to_be_bytes().to_vec();
                let surrogate = surrogate_for(base + i);
                let _ = s.engine.put(nodedb::engine::kv::KvPutParams {
                    database_id: DATABASE_ID,
                    tenant_id: TENANT_ID,
                    collection: "b",
                    key: &key,
                    value: &value,
                    ttl_ms: 0,
                    now_ms: now,
                    surrogate,
                });
            }
            s.round += 1;
        });
    });
}

#[flux::bench(group = "batch_kv_insert", severity = "critical")]
fn sqlite_kv_batch_insert(b: &mut Bencher) {
    SQLITE_KV_BATCH.with(|cell| {
        let mut s = cell.borrow_mut();
        let value = [0u8; 64];
        b.iter(|| {
            let base = s.round * BATCH_SIZE;
            let tx = s.conn.unchecked_transaction().unwrap();
            {
                let mut stmt = s
                    .conn
                    .prepare_cached("INSERT OR REPLACE INTO kv(key,val) VALUES(?1,?2)")
                    .unwrap();
                for i in 0..BATCH_SIZE {
                    let key = (base + i).to_be_bytes().to_vec();
                    let _ = stmt.execute(rusqlite::params![key, &value]);
                }
            }
            let _ = black_box(tx.commit());
            s.round += 1;
        });
    });
}

// ===========================================================================
// Verifications
// ===========================================================================

#[flux::verify(
    expr = "origin_kv_batch_insert < sqlite_kv_batch_insert",
    severity = "critical"
)]
struct OriginKvBatchFasterThanSqlite;

#[flux::verify(
    expr = "origin_batch_insert < sqlite_batch_insert",
    severity = "critical"
)]
struct OriginDocBatchFasterThanSqlite;

// ===========================================================================
// Synthetic speedup metrics
// ===========================================================================

#[flux::synthetic(
    id = "batch_kv_origin_vs_sqlite",
    formula = "sqlite_kv_batch_insert / origin_kv_batch_insert",
    unit = "x"
)]
struct BatchKvOriginVsSqlite;

#[flux::synthetic(
    id = "batch_doc_origin_vs_sqlite",
    formula = "sqlite_batch_insert / origin_batch_insert",
    unit = "x"
)]
struct BatchDocOriginVsSqlite;

#[flux::synthetic(
    id = "batch_doc_lite_vs_sqlite",
    formula = "sqlite_batch_insert / lite_batch_insert",
    unit = "x"
)]
struct BatchDocLiteVsSqlite;

// ===========================================================================
// Main: no server needed (engine-level only)
// ===========================================================================

fn main() {
    if let Err(e) = fluxbench::run() {
        eprintln!("Error: {e}");
        std::process::exit(1);
    }
}
