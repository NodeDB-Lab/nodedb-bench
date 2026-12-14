#![allow(dead_code)]
//! KV engine benchmarks: Origin vs Lite vs SQLite vs Redis.
//!
//! Engine-level: Origin KvEngine (hash table) vs Lite KV (CRDT + redb) vs SQLite.
//! Wire-level: NodeDB RESP (:6381) vs Redis (:6379).
//! Document baseline: Origin Document (redb B-Tree) for context.
//!
//! NodeDB server is spawned as a child process with RESP on :6381.
//! Redis must be running on :6379.

use std::cell::RefCell;
use std::hint::black_box;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};

use fluxbench::flux;
use fluxbench::prelude::*;
use nodedb::engine::document::store::StorageKey;

const DATABASE_ID: u64 = 0;
const TENANT_ID: u64 = 1;

/// Surrogate bound to the key at `index`. Surrogates start at 1.
fn surrogate_for(index: usize) -> nodedb_types::Surrogate {
    nodedb_types::Surrogate::new(index as u32 + 1)
}

/// Document storage key for the record at `index`.
fn storage_key_for(index: usize) -> StorageKey {
    StorageKey::for_surrogate(surrogate_for(index))
}

// ===========================================================================
// Persistent state (survives across fluxbench iterations)
// ===========================================================================

struct OriginKv {
    engine: nodedb::engine::kv::KvEngine,
    keys: Vec<Vec<u8>>,
    now: u64,
    i: usize,
}

impl OriginKv {
    fn new() -> Self {
        let mut engine = nodedb::engine::kv::KvEngine::new(
            nodedb::engine::kv::current_ms(),
            16384,
            0.75,
            8,
            64,
            1000,
            1024,
        );
        let now = nodedb::engine::kv::current_ms();
        let keys: Vec<Vec<u8>> = (0..10_000u32).map(|i| i.to_be_bytes().to_vec()).collect();
        for (i, key) in keys.iter().enumerate() {
            let _ = engine.put(nodedb::engine::kv::KvPutParams {
                database_id: DATABASE_ID,
                tenant_id: TENANT_ID,
                collection: "b",
                key,
                value: &[0u8; 64],
                ttl_ms: 0,
                now_ms: now,
                surrogate: surrogate_for(i),
            });
        }
        Self {
            engine,
            keys,
            now,
            i: 0,
        }
    }
}

struct LiteKv {
    db: std::sync::Arc<nodedb_lite::NodeDbLite<nodedb_lite::PagedbStorageMem>>,
    rt: tokio::runtime::Runtime,
    keys: Vec<String>,
    i: usize,
}

impl LiteKv {
    fn new() -> Self {
        let rt = tokio::runtime::Runtime::new().unwrap();
        let storage = rt
            .block_on(nodedb_lite::PagedbStorageMem::open_in_memory())
            .unwrap();
        let db = rt.block_on(nodedb_lite::NodeDbLite::open(storage)).unwrap();
        let keys: Vec<String> = (0..10_000u32).map(|i| format!("k:{i:05}")).collect();
        for key in &keys {
            rt.block_on(db.kv_put("b", key, &[0u8; 64])).unwrap();
        }
        Self { db, rt, keys, i: 0 }
    }
}

struct OriginDoc {
    sparse: nodedb::engine::sparse::btree::SparseEngine,
    keys: Vec<StorageKey>,
    _dir: tempfile::TempDir,
    i: usize,
    sys_from: i64,
}

impl OriginDoc {
    fn new() -> Self {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("bench.redb");
        let sparse = nodedb::engine::sparse::btree::SparseEngine::open(&path).unwrap();
        let keys: Vec<StorageKey> = (0..10_000usize).map(storage_key_for).collect();
        for (idx, key) in keys.iter().enumerate() {
            sparse
                .put(DATABASE_ID, TENANT_ID, "b", key, &[0u8; 64], idx as i64 + 1)
                .unwrap();
        }
        let sys_from = keys.len() as i64 + 1;
        Self {
            sparse,
            keys,
            _dir: dir,
            i: 0,
            sys_from,
        }
    }
}

struct Sqlite {
    conn: rusqlite::Connection,
    keys: Vec<Vec<u8>>,
    i: usize,
}

impl Sqlite {
    fn new() -> Self {
        let conn = rusqlite::Connection::open_in_memory().unwrap();
        conn.execute_batch(
            "PRAGMA journal_mode=WAL;\
             PRAGMA synchronous=NORMAL;\
             CREATE TABLE kv (key BLOB PRIMARY KEY, val BLOB NOT NULL);",
        )
        .unwrap();
        let keys: Vec<Vec<u8>> = (0..10_000u32).map(|i| i.to_be_bytes().to_vec()).collect();
        {
            let tx = conn.unchecked_transaction().unwrap();
            let mut stmt = conn
                .prepare_cached("INSERT OR REPLACE INTO kv(key,val) VALUES(?1,?2)")
                .unwrap();
            for key in &keys {
                stmt.execute(rusqlite::params![key, &[0u8; 64]]).unwrap();
            }
            tx.commit().unwrap();
        }
        Self { conn, keys, i: 0 }
    }
}

thread_local! {
    static ORIGIN_KV: RefCell<OriginKv> = RefCell::new(OriginKv::new());
    static LITE_KV: RefCell<LiteKv> = RefCell::new(LiteKv::new());
    static ORIGIN_DOC: RefCell<OriginDoc> = RefCell::new(OriginDoc::new());
    static SQLITE_KV: RefCell<Sqlite> = RefCell::new(Sqlite::new());
    static WIRE_NDB: RefCell<Option<redis::Connection>> = const { RefCell::new(None) };
    static WIRE_REDIS: RefCell<Option<redis::Connection>> = const { RefCell::new(None) };
}

fn ensure_conn(cell: &RefCell<Option<redis::Connection>>, port: u16, prefix: &str) -> bool {
    let mut conn = cell.borrow_mut();
    if conn.is_none() {
        let client = match redis::Client::open(format!("redis://127.0.0.1:{port}/")) {
            Ok(c) => c,
            Err(_) => return false,
        };
        let mut c = match client.get_connection() {
            Ok(c) => c,
            Err(_) => return false,
        };
        for i in 0..1_000u32 {
            let _: redis::RedisResult<()> = redis::cmd("SET")
                .arg(format!("{prefix}{i:04}"))
                .arg("v")
                .query(&mut c);
        }
        *conn = Some(c);
    }
    true
}

// ===========================================================================
// Engine GET: Origin KV vs Lite KV vs Origin Document
// ===========================================================================

#[flux::bench(group = "engine_get", severity = "critical")]
fn origin_kv_get(b: &mut Bencher) {
    ORIGIN_KV.with(|cell| {
        let mut s = cell.borrow_mut();
        let now = s.now;
        b.iter(|| {
            let key = &s.keys[s.i % 10_000];
            let _ = black_box(s.engine.get(DATABASE_ID, TENANT_ID, "b", key, now));
            s.i += 1;
        });
    });
}

#[flux::bench(
    group = "engine_get",
    severity = "critical",
    warmup = "2s",
    measurement = "3s",
    max_iterations = 10_000_000
)]
fn lite_kv_get(b: &mut Bencher) {
    LITE_KV.with(|cell| {
        let mut s = cell.borrow_mut();
        b.iter(|| {
            let key = &s.keys[s.i % 10_000];
            let _ = black_box(s.rt.block_on(s.db.kv_get("b", key)));
            s.i += 1;
        });
    });
}

#[flux::bench(group = "engine_get", severity = "critical")]
fn origin_doc_get(b: &mut Bencher) {
    ORIGIN_DOC.with(|cell| {
        let mut s = cell.borrow_mut();
        b.iter(|| {
            let key = &s.keys[s.i % 10_000];
            let _ = black_box(s.sparse.get(DATABASE_ID, TENANT_ID, "b", key));
            s.i += 1;
        });
    });
}

#[flux::bench(group = "engine_get", severity = "critical")]
fn sqlite_kv_get(b: &mut Bencher) {
    SQLITE_KV.with(|cell| {
        let s = cell.borrow();
        let mut stmt = s
            .conn
            .prepare_cached("SELECT val FROM kv WHERE key=?1")
            .unwrap();
        static I: AtomicUsize = AtomicUsize::new(0);
        b.iter(|| {
            let idx = I.fetch_add(1, Ordering::Relaxed);
            let key = &s.keys[idx % 10_000];
            let r: rusqlite::Result<Vec<u8>> =
                stmt.query_row(rusqlite::params![key], |row| row.get(0));
            let _ = black_box(r);
        });
    });
}

// ===========================================================================
// Engine SET: Origin KV vs Lite KV vs Origin Document vs SQLite
// ===========================================================================

#[flux::bench(group = "engine_set", severity = "critical")]
fn origin_kv_set(b: &mut Bencher) {
    ORIGIN_KV.with(|cell| {
        let mut s = cell.borrow_mut();
        let now = s.now;
        let value = [0u8; 64];
        b.iter(|| {
            let idx = s.i % 10_000;
            let key = s.keys[idx].clone();
            let surrogate = surrogate_for(idx);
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
            s.i += 1;
        });
    });
}

#[flux::bench(group = "engine_set", severity = "critical")]
fn lite_kv_set(b: &mut Bencher) {
    LITE_KV.with(|cell| {
        let mut s = cell.borrow_mut();
        let value = [0u8; 64];
        b.iter(|| {
            let key = &s.keys[s.i % 10_000];
            let _ = s.rt.block_on(s.db.kv_put("b", key, &value));
            s.i += 1;
        });
    });
}

#[flux::bench(group = "engine_set", severity = "critical")]
fn origin_doc_set(b: &mut Bencher) {
    ORIGIN_DOC.with(|cell| {
        let mut s = cell.borrow_mut();
        let value = [0u8; 64];
        b.iter(|| {
            s.sys_from += 1;
            let sys_from = s.sys_from;
            let idx = s.i % 10_000;
            let key = &s.keys[idx];
            let _ = s
                .sparse
                .put(DATABASE_ID, TENANT_ID, "b", key, &value, sys_from);
            s.i += 1;
        });
    });
}

#[flux::bench(group = "engine_set", severity = "critical")]
fn sqlite_kv_set(b: &mut Bencher) {
    SQLITE_KV.with(|cell| {
        let s = cell.borrow();
        let value = [0u8; 64];
        let mut stmt = s
            .conn
            .prepare_cached("INSERT OR REPLACE INTO kv(key,val) VALUES(?1,?2)")
            .unwrap();
        static I: AtomicUsize = AtomicUsize::new(0);
        b.iter(|| {
            let idx = I.fetch_add(1, Ordering::Relaxed);
            let key = &s.keys[idx % 10_000];
            let _ = stmt.execute(rusqlite::params![key, &value]);
        });
    });
}

// ===========================================================================
// Engine DELETE: Origin KV vs Lite KV vs Origin Document vs SQLite
// ===========================================================================

#[flux::bench(group = "engine_delete", severity = "critical")]
fn origin_doc_delete(b: &mut Bencher) {
    ORIGIN_DOC.with(|cell| {
        let mut s = cell.borrow_mut();
        let value = [0u8; 64];
        b.iter(|| {
            s.sys_from += 1;
            let del_ts = s.sys_from;
            s.sys_from += 1;
            let put_ts = s.sys_from;
            let idx = s.i % 10_000;
            let key = &s.keys[idx];
            let _ = s.sparse.delete(DATABASE_ID, TENANT_ID, "b", key, del_ts);
            let _ = s
                .sparse
                .put(DATABASE_ID, TENANT_ID, "b", key, &value, put_ts);
            s.i += 1;
        });
    });
}

#[flux::bench(group = "engine_delete", severity = "critical")]
fn origin_kv_delete(b: &mut Bencher) {
    ORIGIN_KV.with(|cell| {
        let mut s = cell.borrow_mut();
        let now = s.now;
        let value = [0u8; 64];
        b.iter(|| {
            let idx = s.i % 10_000;
            let key = s.keys[idx].clone();
            let surrogate = surrogate_for(idx);
            s.engine
                .delete(DATABASE_ID, TENANT_ID, "b", std::slice::from_ref(&key), now);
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
            s.i += 1;
        });
    });
}

#[flux::bench(group = "engine_delete", severity = "critical")]
fn lite_kv_delete(b: &mut Bencher) {
    LITE_KV.with(|cell| {
        let mut s = cell.borrow_mut();
        let value = [0u8; 64];
        b.iter(|| {
            let key = &s.keys[s.i % 10_000];
            let _ = s.rt.block_on(s.db.kv_delete("b", key));
            let _ = s.rt.block_on(s.db.kv_put("b", key, &value));
            s.i += 1;
        });
    });
}

#[flux::bench(group = "engine_delete", severity = "critical")]
fn sqlite_kv_delete(b: &mut Bencher) {
    SQLITE_KV.with(|cell| {
        let s = cell.borrow();
        let value = [0u8; 64];
        let mut del = s
            .conn
            .prepare_cached("DELETE FROM kv WHERE key=?1")
            .unwrap();
        let mut ins = s
            .conn
            .prepare_cached("INSERT OR REPLACE INTO kv(key,val) VALUES(?1,?2)")
            .unwrap();
        static I: AtomicUsize = AtomicUsize::new(0);
        b.iter(|| {
            let idx = I.fetch_add(1, Ordering::Relaxed);
            let key = &s.keys[idx % 10_000];
            let _ = del.execute(rusqlite::params![key]);
            let _ = ins.execute(rusqlite::params![key, &value]);
        });
    });
}

// ===========================================================================
// Wire GET: NodeDB RESP vs Redis
// ===========================================================================

#[flux::bench(group = "wire_get", severity = "critical")]
fn wire_nodedb_get(b: &mut Bencher) {
    if !WIRE_NDB.with(|c| ensure_conn(c, 6381, "bk:")) {
        return;
    }
    WIRE_NDB.with(|cell| {
        let mut conn = cell.borrow_mut();
        let conn = conn.as_mut().unwrap();
        static I: AtomicU32 = AtomicU32::new(0);
        b.iter(|| {
            let idx = I.fetch_add(1, Ordering::Relaxed);
            let key = format!("bk:{:04}", idx % 1_000);
            let r: redis::RedisResult<Option<String>> = redis::cmd("GET").arg(&key).query(conn);
            let _ = black_box(r);
        });
    });
}

#[flux::bench(group = "wire_get", severity = "critical")]
fn wire_redis_get(b: &mut Bencher) {
    if !WIRE_REDIS.with(|c| ensure_conn(c, 6379, "rk:")) {
        return;
    }
    WIRE_REDIS.with(|cell| {
        let mut conn = cell.borrow_mut();
        let conn = conn.as_mut().unwrap();
        static I: AtomicU32 = AtomicU32::new(0);
        b.iter(|| {
            let idx = I.fetch_add(1, Ordering::Relaxed);
            let key = format!("rk:{:04}", idx % 1_000);
            let r: redis::RedisResult<Option<String>> = redis::cmd("GET").arg(&key).query(conn);
            let _ = black_box(r);
        });
    });
}

// ===========================================================================
// Wire SET: NodeDB RESP vs Redis
// ===========================================================================

#[flux::bench(group = "wire_set", severity = "critical")]
fn wire_nodedb_set(b: &mut Bencher) {
    if !WIRE_NDB.with(|c| ensure_conn(c, 6381, "bs:")) {
        return;
    }
    WIRE_NDB.with(|cell| {
        let mut conn = cell.borrow_mut();
        let conn = conn.as_mut().unwrap();
        static I: AtomicU32 = AtomicU32::new(0);
        b.iter(|| {
            let idx = I.fetch_add(1, Ordering::Relaxed);
            let key = format!("bs:{idx:05}");
            let _: redis::RedisResult<()> =
                redis::cmd("SET").arg(&key).arg("v64pad_xxxxx").query(conn);
        });
    });
}

#[flux::bench(group = "wire_set", severity = "critical")]
fn wire_redis_set(b: &mut Bencher) {
    if !WIRE_REDIS.with(|c| ensure_conn(c, 6379, "rs:")) {
        return;
    }
    WIRE_REDIS.with(|cell| {
        let mut conn = cell.borrow_mut();
        let conn = conn.as_mut().unwrap();
        static I: AtomicU32 = AtomicU32::new(0);
        b.iter(|| {
            let idx = I.fetch_add(1, Ordering::Relaxed);
            let key = format!("rs:{idx:05}");
            let _: redis::RedisResult<()> =
                redis::cmd("SET").arg(&key).arg("v64pad_xxxxx").query(conn);
        });
    });
}

// ===========================================================================
// Wire DELETE: NodeDB RESP vs Redis
// ===========================================================================

#[flux::bench(group = "wire_delete", severity = "critical")]
fn wire_nodedb_delete(b: &mut Bencher) {
    if !WIRE_NDB.with(|c| ensure_conn(c, 6381, "bd:")) {
        return;
    }
    WIRE_NDB.with(|cell| {
        let mut conn = cell.borrow_mut();
        let conn = conn.as_mut().unwrap();
        static I: AtomicU32 = AtomicU32::new(0);
        b.iter(|| {
            let idx = I.fetch_add(1, Ordering::Relaxed);
            let key = format!("bd:{idx:05}");
            let _: redis::RedisResult<()> = redis::cmd("SET").arg(&key).arg("v").query(conn);
            let r: redis::RedisResult<i64> = redis::cmd("DEL").arg(&key).query(conn);
            let _ = black_box(r);
        });
    });
}

#[flux::bench(group = "wire_delete", severity = "critical")]
fn wire_redis_delete(b: &mut Bencher) {
    if !WIRE_REDIS.with(|c| ensure_conn(c, 6379, "rd:")) {
        return;
    }
    WIRE_REDIS.with(|cell| {
        let mut conn = cell.borrow_mut();
        let conn = conn.as_mut().unwrap();
        static I: AtomicU32 = AtomicU32::new(0);
        b.iter(|| {
            let idx = I.fetch_add(1, Ordering::Relaxed);
            let key = format!("rd:{idx:05}");
            let _: redis::RedisResult<()> = redis::cmd("SET").arg(&key).arg("v").query(conn);
            let r: redis::RedisResult<i64> = redis::cmd("DEL").arg(&key).query(conn);
            let _ = black_box(r);
        });
    });
}

// ===========================================================================
// Verifications
// ===========================================================================

#[flux::verify(expr = "origin_kv_get < origin_doc_get", severity = "critical")]
struct KvFasterThanDocGet;

#[flux::verify(expr = "origin_kv_set < origin_doc_set", severity = "critical")]
struct KvFasterThanDocSet;

#[flux::verify(expr = "origin_kv_get < lite_kv_get", severity = "critical")]
struct OriginFasterThanLiteGet;

#[flux::verify(expr = "origin_kv_set < lite_kv_set", severity = "critical")]
struct OriginFasterThanLiteSet;

#[flux::verify(expr = "origin_kv_get < sqlite_kv_get", severity = "critical")]
struct OriginFasterThanSqliteGet;

#[flux::verify(expr = "lite_kv_get < sqlite_kv_get", severity = "critical")]
struct LiteFasterThanSqliteGet;

// ===========================================================================
// Synthetic speedup metrics
// ===========================================================================

#[flux::synthetic(
    id = "get_kv_vs_doc",
    formula = "origin_doc_get / origin_kv_get",
    unit = "x"
)]
struct GetKvVsDoc;

#[flux::synthetic(
    id = "set_kv_vs_doc",
    formula = "origin_doc_set / origin_kv_set",
    unit = "x"
)]
struct SetKvVsDoc;

#[flux::synthetic(
    id = "get_origin_vs_lite",
    formula = "lite_kv_get / origin_kv_get",
    unit = "x"
)]
struct GetOriginVsLite;

#[flux::synthetic(
    id = "set_origin_vs_lite",
    formula = "lite_kv_set / origin_kv_set",
    unit = "x"
)]
struct SetOriginVsLite;

#[flux::synthetic(
    id = "get_origin_vs_sqlite",
    formula = "sqlite_kv_get / origin_kv_get",
    unit = "x"
)]
struct GetOriginVsSqlite;

#[flux::synthetic(
    id = "get_lite_vs_sqlite",
    formula = "sqlite_kv_get / lite_kv_get",
    unit = "x"
)]
struct GetLiteVsSqlite;

#[flux::synthetic(
    id = "set_origin_vs_sqlite",
    formula = "sqlite_kv_set / origin_kv_set",
    unit = "x"
)]
struct SetOriginVsSqlite;

#[flux::synthetic(
    id = "set_lite_vs_sqlite",
    formula = "sqlite_kv_set / lite_kv_set",
    unit = "x"
)]
struct SetLiteVsSqlite;

#[flux::synthetic(
    id = "wire_get_vs_redis",
    formula = "wire_redis_get / wire_nodedb_get",
    unit = "x"
)]
struct WireGetVsRedis;

#[flux::synthetic(
    id = "wire_set_vs_redis",
    formula = "wire_redis_set / wire_nodedb_set",
    unit = "x"
)]
struct WireSetVsRedis;

#[flux::synthetic(
    id = "wire_del_vs_redis",
    formula = "wire_redis_delete / wire_nodedb_delete",
    unit = "x"
)]
struct WireDelVsRedis;

// ===========================================================================
// Main: spawn NodeDB server, run benchmarks, cleanup
// ===========================================================================

fn main() {
    let _server = nodedb_bench::server::ManagedServer::spawn_resp(6381);

    let res = fluxbench::run();
    drop(_server);
    if let Err(e) = res {
        eprintln!("Error: {e}");
        std::process::exit(1);
    }
}
