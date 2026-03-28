#![allow(dead_code, unsafe_code)]
//! KV engine benchmarks: Origin vs Lite vs Redis.
//!
//! Engine-level: Origin KvEngine (hash table) vs Lite KV (CRDT + redb).
//! Wire-level: NodeDB RESP (:6381) vs Redis (:6379).
//! Document baseline: Origin Document (redb B-Tree) for context.
//!
//! NodeDB server is spawned as a child process with RESP on :6381.
//! Redis must be running on :6379.

use std::cell::RefCell;
use std::hint::black_box;

use fluxbench::flux;
use fluxbench::prelude::*;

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
        for key in &keys {
            engine.put(1, "b", key, &[0u8; 64], 0, now);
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
    db: nodedb_lite::NodeDbLite<nodedb_lite::storage::redb_storage::RedbStorage>,
    keys: Vec<String>,
    i: usize,
}

impl LiteKv {
    fn new() -> Self {
        let rt = tokio::runtime::Runtime::new().unwrap();
        let storage = nodedb_lite::storage::redb_storage::RedbStorage::open_in_memory().unwrap();
        let db = rt
            .block_on(nodedb_lite::NodeDbLite::open(storage, 1))
            .unwrap();
        let keys: Vec<String> = (0..10_000u32).map(|i| format!("k:{i:05}")).collect();
        for key in &keys {
            db.kv_put("b", key, &[0u8; 64]).unwrap();
        }
        Self { db, keys, i: 0 }
    }
}

struct OriginDoc {
    sparse: nodedb::engine::sparse::btree::SparseEngine,
    keys: Vec<String>,
    _dir: tempfile::TempDir,
    i: usize,
}

impl OriginDoc {
    fn new() -> Self {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("bench.redb");
        let sparse = nodedb::engine::sparse::btree::SparseEngine::open(&path).unwrap();
        let keys: Vec<String> = (0..10_000u32).map(|i| format!("k:{i:05}")).collect();
        for key in &keys {
            sparse.put(1, "b", key, &[0u8; 64]).unwrap();
        }
        Self {
            sparse,
            keys,
            _dir: dir,
            i: 0,
        }
    }
}

thread_local! {
    static ORIGIN_KV: RefCell<OriginKv> = RefCell::new(OriginKv::new());
    static LITE_KV: RefCell<LiteKv> = RefCell::new(LiteKv::new());
    static ORIGIN_DOC: RefCell<OriginDoc> = RefCell::new(OriginDoc::new());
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
            let _ = black_box(s.engine.get(1, "b", key, now));
            s.i += 1;
        });
    });
}

#[flux::bench(group = "engine_get", severity = "critical")]
fn lite_kv_get(b: &mut Bencher) {
    LITE_KV.with(|cell| {
        let mut s = cell.borrow_mut();
        b.iter(|| {
            let key = &s.keys[s.i % 10_000];
            let _ = black_box(s.db.kv_get("b", key));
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
            let _ = black_box(s.sparse.get(1, "b", key));
            s.i += 1;
        });
    });
}

// ===========================================================================
// Engine SET: Origin KV vs Lite KV vs Origin Document
// ===========================================================================

#[flux::bench(group = "engine_set", severity = "critical")]
fn origin_kv_set(b: &mut Bencher) {
    ORIGIN_KV.with(|cell| {
        let mut s = cell.borrow_mut();
        let now = s.now;
        let value = [0u8; 64];
        b.iter(|| {
            let key = s.keys[s.i % 10_000].clone();
            s.engine.put(1, "b", &key, &value, 0, now);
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
            let _ = s.db.kv_put("b", key, &value);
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
            let key = &s.keys[s.i % 10_000];
            let _ = s.sparse.put(1, "b", key, &value);
            s.i += 1;
        });
    });
}

// ===========================================================================
// Engine DELETE: Origin KV vs Lite KV vs Origin Document
// ===========================================================================

#[flux::bench(group = "engine_delete", severity = "critical")]
fn origin_doc_delete(b: &mut Bencher) {
    ORIGIN_DOC.with(|cell| {
        let mut s = cell.borrow_mut();
        let value = [0u8; 64];
        b.iter(|| {
            let key = &s.keys[s.i % 10_000];
            let _ = s.sparse.delete(1, "b", key);
            let _ = s.sparse.put(1, "b", key, &value);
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
            let key = s.keys[s.i % 10_000].clone();
            s.engine.delete(1, "b", &[key.clone()], now);
            s.engine.put(1, "b", &key, &value, 0, now);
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
            let _ = s.db.kv_delete("b", key);
            let _ = s.db.kv_put("b", key, &value);
            s.i += 1;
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
        static mut I: u32 = 0;
        b.iter(|| {
            let key = format!("bk:{:04}", unsafe { I } % 1_000);
            let r: redis::RedisResult<Option<String>> = redis::cmd("GET").arg(&key).query(conn);
            let _ = black_box(r);
            unsafe {
                I += 1;
            }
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
        static mut I: u32 = 0;
        b.iter(|| {
            let key = format!("rk:{:04}", unsafe { I } % 1_000);
            let r: redis::RedisResult<Option<String>> = redis::cmd("GET").arg(&key).query(conn);
            let _ = black_box(r);
            unsafe {
                I += 1;
            }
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
        static mut I: u32 = 0;
        b.iter(|| {
            let key = format!("bs:{:05}", unsafe { I });
            let _: redis::RedisResult<()> =
                redis::cmd("SET").arg(&key).arg("v64pad_xxxxx").query(conn);
            unsafe {
                I += 1;
            }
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
        static mut I: u32 = 0;
        b.iter(|| {
            let key = format!("rs:{:05}", unsafe { I });
            let _: redis::RedisResult<()> =
                redis::cmd("SET").arg(&key).arg("v64pad_xxxxx").query(conn);
            unsafe {
                I += 1;
            }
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
        static mut I: u32 = 0;
        b.iter(|| {
            let key = format!("bd:{:05}", unsafe { I });
            let _: redis::RedisResult<()> = redis::cmd("SET").arg(&key).arg("v").query(conn);
            let r: redis::RedisResult<i64> = redis::cmd("DEL").arg(&key).query(conn);
            let _ = black_box(r);
            unsafe {
                I += 1;
            }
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
        static mut I: u32 = 0;
        b.iter(|| {
            let key = format!("rd:{:05}", unsafe { I });
            let _: redis::RedisResult<()> = redis::cmd("SET").arg(&key).arg("v").query(conn);
            let r: redis::RedisResult<i64> = redis::cmd("DEL").arg(&key).query(conn);
            let _ = black_box(r);
            unsafe {
                I += 1;
            }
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
    let data_dir = tempfile::tempdir().expect("tempdir");

    // Find the nodedb binary.
    let bin = std::env::var("NODEDB_BIN").unwrap_or_else(|_| {
        // Common locations when built from the nodedb workspace.
        for p in ["../nodedb/target/release/nodedb", "target/release/nodedb"] {
            if std::path::Path::new(p).exists() {
                return p.to_string();
            }
        }
        "nodedb".to_string()
    });

    eprintln!("Spawning NodeDB: {bin}");
    let mut server_proc = std::process::Command::new(&bin)
        .env("NODEDB_DATA_DIR", data_dir.path())
        .env("NODEDB_RESP_LISTEN", "127.0.0.1:6381")
        .env("RUST_LOG", "warn")
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn()
        .ok();

    if server_proc.is_some() {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        loop {
            if std::time::Instant::now() > deadline {
                eprintln!("WARNING: NodeDB not ready in 10s");
                break;
            }
            if std::net::TcpStream::connect("127.0.0.1:6381").is_ok() {
                eprintln!("NodeDB RESP ready on :6381");
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(100));
        }
    }

    let result = fluxbench::run();

    if let Some(ref mut p) = server_proc {
        let _ = p.kill();
        let _ = p.wait();
    }

    result.unwrap();
}
