#![allow(dead_code, unsafe_code)]
//! Document engine benchmarks: Origin vs Lite vs SQLite.
//!
//! Engine-level: Origin DocumentEngine (MessagePack + secondary indexes)
//!               vs Lite Document (CRDT + Loro) vs SQLite (JSON1 extension).
//!
//! Benchmarks cover: insert, get-by-id, and indexed field query.

use std::cell::RefCell;
use std::hint::black_box;
use std::sync::atomic::{AtomicUsize, Ordering};

use fluxbench::flux;
use fluxbench::prelude::*;
use nodedb::engine::document::store::StorageKey;
use nodedb_client::NodeDb;

const DATABASE_ID: u64 = 0;
const TENANT_ID: u64 = 1;

/// Storage key for the document at `index`. Surrogates start at 1.
fn storage_key_for(index: usize) -> StorageKey {
    StorageKey::for_surrogate(nodedb_types::Surrogate::new(index as u32 + 1))
}

// ===========================================================================
// Persistent state (survives across fluxbench iterations)
// ===========================================================================

struct OriginDocState {
    sparse: nodedb::engine::sparse::btree::SparseEngine,
    doc_engine: OriginDocEngine,
    ids: Vec<StorageKey>,
    _dir: tempfile::TempDir,
    i: usize,
}

/// Wrapper because DocumentEngine borrows SparseEngine.
/// We initialise it once per thread and keep it alive.
struct OriginDocEngine {
    sparse_ptr: *const nodedb::engine::sparse::btree::SparseEngine,
    database_id: u64,
    tenant_id: u64,
}

impl OriginDocEngine {
    fn engine(&self) -> nodedb::engine::document::store::DocumentEngine<'_> {
        let sparse = unsafe { &*self.sparse_ptr };
        let mut engine = nodedb::engine::document::store::DocumentEngine::new(
            sparse,
            self.database_id,
            self.tenant_id,
        );
        let config =
            nodedb::engine::document::store::CollectionConfig::new("users").with_index("email");
        engine.register_collection(config);
        engine
    }
}

impl OriginDocState {
    fn new() -> Self {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("bench.redb");
        let sparse = nodedb::engine::sparse::btree::SparseEngine::open(&path).unwrap();
        let sparse_ptr = &sparse as *const _;
        let doc_helper = OriginDocEngine {
            sparse_ptr,
            database_id: DATABASE_ID,
            tenant_id: TENANT_ID,
        };

        let ids: Vec<StorageKey> = (0..10_000usize).map(storage_key_for).collect();

        // Pre-populate with JSON documents.
        {
            let engine = doc_helper.engine();
            for (idx, id) in ids.iter().enumerate() {
                let doc = serde_json::json!({
                    "name": format!("User {idx}"),
                    "email": format!("user{idx}@example.com"),
                    "age": 20 + (idx % 60),
                    "bio": "x".repeat(64),
                });
                engine.put("users", id, &doc).unwrap();
            }
        }

        Self {
            sparse,
            doc_engine: OriginDocEngine {
                sparse_ptr: std::ptr::null(), // Fixed below.
                database_id: DATABASE_ID,
                tenant_id: TENANT_ID,
            },
            ids,
            _dir: dir,
            i: 0,
        }
    }

    fn fix_ptr(&mut self) {
        self.doc_engine.sparse_ptr = &self.sparse as *const _;
    }

    fn engine(&self) -> nodedb::engine::document::store::DocumentEngine<'_> {
        self.doc_engine.engine()
    }
}

struct LiteDocState {
    db: std::sync::Arc<nodedb_lite::NodeDbLite<nodedb_lite::PagedbStorageMem>>,
    rt: tokio::runtime::Runtime,
    ids: Vec<String>,
    i: usize,
}

impl LiteDocState {
    fn new() -> Self {
        let rt = tokio::runtime::Runtime::new().unwrap();
        let storage = rt
            .block_on(nodedb_lite::PagedbStorageMem::open_in_memory())
            .unwrap();
        let db = rt.block_on(nodedb_lite::NodeDbLite::open(storage)).unwrap();
        let ids: Vec<String> = (0..10_000u32).map(|i| format!("doc:{i:05}")).collect();

        // Pre-populate.
        for (idx, id) in ids.iter().enumerate() {
            let mut doc = nodedb_types::document::Document::new(id.clone());
            doc.set(
                "name",
                nodedb_types::value::Value::String(format!("User {idx}")),
            );
            doc.set(
                "email",
                nodedb_types::value::Value::String(format!("user{idx}@example.com")),
            );
            doc.set(
                "age",
                nodedb_types::value::Value::Integer(20 + (idx as i64 % 60)),
            );
            doc.set("bio", nodedb_types::value::Value::String("x".repeat(64)));
            rt.block_on(db.document_put("users", doc)).unwrap();
        }
        Self { db, rt, ids, i: 0 }
    }
}

struct SqliteDocState {
    conn: rusqlite::Connection,
    ids: Vec<String>,
    i: usize,
}

impl SqliteDocState {
    fn new() -> Self {
        let conn = rusqlite::Connection::open_in_memory().unwrap();
        conn.execute_batch(
            "PRAGMA journal_mode=WAL;\
             PRAGMA synchronous=NORMAL;\
             CREATE TABLE docs (\
                 id TEXT PRIMARY KEY,\
                 data TEXT NOT NULL\
             );\
             CREATE INDEX idx_email ON docs(json_extract(data, '$.email'));",
        )
        .unwrap();

        let ids: Vec<String> = (0..10_000u32).map(|i| format!("doc:{i:05}")).collect();
        {
            let tx = conn.unchecked_transaction().unwrap();
            let mut stmt = conn
                .prepare_cached("INSERT OR REPLACE INTO docs(id,data) VALUES(?1,?2)")
                .unwrap();
            for (idx, id) in ids.iter().enumerate() {
                let json = serde_json::json!({
                    "name": format!("User {idx}"),
                    "email": format!("user{idx}@example.com"),
                    "age": 20 + (idx % 60),
                    "bio": "x".repeat(64),
                });
                stmt.execute(rusqlite::params![id, json.to_string()])
                    .unwrap();
            }
            tx.commit().unwrap();
        }
        Self { conn, ids, i: 0 }
    }
}

thread_local! {
    static ORIGIN_DOC: RefCell<OriginDocState> = RefCell::new({
        let mut s = OriginDocState::new();
        s.fix_ptr();
        s
    });
    static LITE_DOC: RefCell<LiteDocState> = RefCell::new(LiteDocState::new());
    static SQLITE_DOC: RefCell<SqliteDocState> = RefCell::new(SqliteDocState::new());
}

// ===========================================================================
// Document INSERT: Origin vs Lite vs SQLite
// ===========================================================================

#[flux::bench(group = "doc_insert", severity = "critical")]
fn origin_doc_insert(b: &mut Bencher) {
    ORIGIN_DOC.with(|cell| {
        let mut s = cell.borrow_mut();
        b.iter(|| {
            let idx = s.i % 10_000;
            let id = &s.ids[idx];
            let doc = serde_json::json!({
                "name": format!("User {idx}"),
                "email": format!("user{idx}@example.com"),
                "age": 20 + (idx % 60),
                "bio": "x".repeat(64),
            });
            let engine = s.engine();
            let _ = black_box(engine.put("users", id, &doc));
            s.i += 1;
        });
    });
}

#[flux::bench(group = "doc_insert", severity = "critical")]
fn lite_doc_insert(b: &mut Bencher) {
    LITE_DOC.with(|cell| {
        let mut s = cell.borrow_mut();
        b.iter(|| {
            let idx = s.i % 10_000;
            let id = &s.ids[idx];
            let mut doc = nodedb_types::document::Document::new(id.clone());
            doc.set(
                "name",
                nodedb_types::value::Value::String(format!("User {idx}")),
            );
            doc.set(
                "email",
                nodedb_types::value::Value::String(format!("user{idx}@example.com")),
            );
            doc.set(
                "age",
                nodedb_types::value::Value::Integer(20 + (idx as i64 % 60)),
            );
            doc.set("bio", nodedb_types::value::Value::String("x".repeat(64)));
            let _ = black_box(s.rt.block_on(s.db.document_put("users", doc)));
            s.i += 1;
        });
    });
}

#[flux::bench(group = "doc_insert", severity = "critical")]
fn sqlite_doc_insert(b: &mut Bencher) {
    SQLITE_DOC.with(|cell| {
        let s = cell.borrow();
        let mut stmt = s
            .conn
            .prepare_cached("INSERT OR REPLACE INTO docs(id,data) VALUES(?1,?2)")
            .unwrap();
        static I: AtomicUsize = AtomicUsize::new(0);
        b.iter(|| {
            let idx = I.fetch_add(1, Ordering::Relaxed) % 10_000;
            let id = &s.ids[idx];
            let json = serde_json::json!({
                "name": format!("User {idx}"),
                "email": format!("user{idx}@example.com"),
                "age": 20 + (idx % 60),
                "bio": "x".repeat(64),
            });
            let _ = black_box(stmt.execute(rusqlite::params![id, json.to_string()]));
        });
    });
}

// ===========================================================================
// Document GET by ID: Origin vs Lite vs SQLite
// ===========================================================================

#[flux::bench(group = "doc_get", severity = "critical")]
fn origin_doc_get(b: &mut Bencher) {
    ORIGIN_DOC.with(|cell| {
        let mut s = cell.borrow_mut();
        b.iter(|| {
            let id = &s.ids[s.i % 10_000];
            let engine = s.engine();
            let _ = black_box(engine.get("users", id));
            s.i += 1;
        });
    });
}

#[flux::bench(group = "doc_get", severity = "critical")]
fn lite_doc_get(b: &mut Bencher) {
    LITE_DOC.with(|cell| {
        let mut s = cell.borrow_mut();
        b.iter(|| {
            let id = &s.ids[s.i % 10_000];
            let _ = black_box(s.rt.block_on(s.db.document_get("users", id)));
            s.i += 1;
        });
    });
}

#[flux::bench(group = "doc_get", severity = "critical")]
fn sqlite_doc_get(b: &mut Bencher) {
    SQLITE_DOC.with(|cell| {
        let s = cell.borrow();
        let mut stmt = s
            .conn
            .prepare_cached("SELECT data FROM docs WHERE id=?1")
            .unwrap();
        static I: AtomicUsize = AtomicUsize::new(0);
        b.iter(|| {
            let idx = I.fetch_add(1, Ordering::Relaxed) % 10_000;
            let id = &s.ids[idx];
            let r: rusqlite::Result<String> =
                stmt.query_row(rusqlite::params![id], |row| row.get(0));
            let _ = black_box(r);
        });
    });
}

// ===========================================================================
// Document QUERY by indexed field: Origin vs SQLite
// (Lite uses CRDT read — no secondary index equivalent, so excluded)
// ===========================================================================

#[flux::bench(group = "doc_query", severity = "critical")]
fn origin_doc_query(b: &mut Bencher) {
    ORIGIN_DOC.with(|cell| {
        let mut s = cell.borrow_mut();
        b.iter(|| {
            let idx = s.i % 10_000;
            let email = format!("user{idx}@example.com");
            let engine = s.engine();
            let _ = black_box(engine.index_lookup("users", "email", &email, None));
            s.i += 1;
        });
    });
}

#[flux::bench(group = "doc_query", severity = "critical")]
fn sqlite_doc_query(b: &mut Bencher) {
    SQLITE_DOC.with(|cell| {
        let s = cell.borrow();
        let mut stmt = s
            .conn
            .prepare_cached("SELECT id FROM docs WHERE json_extract(data,'$.email')=?1")
            .unwrap();
        static I: AtomicUsize = AtomicUsize::new(0);
        b.iter(|| {
            let idx = I.fetch_add(1, Ordering::Relaxed) % 10_000;
            let email = format!("user{idx}@example.com");
            let r: rusqlite::Result<String> =
                stmt.query_row(rusqlite::params![email], |row| row.get(0));
            let _ = black_box(r);
        });
    });
}

// ===========================================================================
// Document DELETE: Origin vs Lite vs SQLite
// ===========================================================================

#[flux::bench(group = "doc_delete", severity = "critical")]
fn origin_doc_delete(b: &mut Bencher) {
    ORIGIN_DOC.with(|cell| {
        let mut s = cell.borrow_mut();
        b.iter(|| {
            let idx = s.i % 10_000;
            let id = &s.ids[idx];
            let engine = s.engine();
            let _ = engine.delete("users", id);
            // Re-insert so the next iteration has data.
            let doc = serde_json::json!({
                "name": format!("User {idx}"),
                "email": format!("user{idx}@example.com"),
                "age": 20 + (idx % 60),
                "bio": "x".repeat(64),
            });
            let _ = engine.put("users", id, &doc);
            s.i += 1;
        });
    });
}

#[flux::bench(group = "doc_delete", severity = "critical")]
fn lite_doc_delete(b: &mut Bencher) {
    LITE_DOC.with(|cell| {
        let mut s = cell.borrow_mut();
        b.iter(|| {
            let idx = s.i % 10_000;
            let id = &s.ids[idx];
            let _ = s.rt.block_on(s.db.document_delete("users", id));
            // Re-insert.
            let mut doc = nodedb_types::document::Document::new(id.clone());
            doc.set(
                "name",
                nodedb_types::value::Value::String(format!("User {idx}")),
            );
            doc.set(
                "email",
                nodedb_types::value::Value::String(format!("user{idx}@example.com")),
            );
            doc.set(
                "age",
                nodedb_types::value::Value::Integer(20 + (idx as i64 % 60)),
            );
            doc.set("bio", nodedb_types::value::Value::String("x".repeat(64)));
            let _ = s.rt.block_on(s.db.document_put("users", doc));
            s.i += 1;
        });
    });
}

#[flux::bench(group = "doc_delete", severity = "critical")]
fn sqlite_doc_delete(b: &mut Bencher) {
    SQLITE_DOC.with(|cell| {
        let s = cell.borrow();
        let mut del = s
            .conn
            .prepare_cached("DELETE FROM docs WHERE id=?1")
            .unwrap();
        let mut ins = s
            .conn
            .prepare_cached("INSERT OR REPLACE INTO docs(id,data) VALUES(?1,?2)")
            .unwrap();
        static I: AtomicUsize = AtomicUsize::new(0);
        b.iter(|| {
            let idx = I.fetch_add(1, Ordering::Relaxed) % 10_000;
            let id = &s.ids[idx];
            let _ = del.execute(rusqlite::params![id]);
            let json = serde_json::json!({
                "name": format!("User {idx}"),
                "email": format!("user{idx}@example.com"),
                "age": 20 + (idx % 60),
                "bio": "x".repeat(64),
            });
            let _ = ins.execute(rusqlite::params![id, json.to_string()]);
        });
    });
}

// ===========================================================================
// Verifications
// ===========================================================================

#[flux::verify(expr = "origin_doc_get < sqlite_doc_get", severity = "critical")]
struct OriginFasterThanSqliteGet;

#[flux::verify(expr = "origin_doc_insert < sqlite_doc_insert", severity = "critical")]
struct OriginFasterThanSqliteInsert;

// ===========================================================================
// Synthetic speedup metrics
// ===========================================================================

#[flux::synthetic(
    id = "doc_get_origin_vs_sqlite",
    formula = "sqlite_doc_get / origin_doc_get",
    unit = "x"
)]
struct DocGetOriginVsSqlite;

#[flux::synthetic(
    id = "doc_insert_origin_vs_sqlite",
    formula = "sqlite_doc_insert / origin_doc_insert",
    unit = "x"
)]
struct DocInsertOriginVsSqlite;

#[flux::synthetic(
    id = "doc_get_lite_vs_sqlite",
    formula = "sqlite_doc_get / lite_doc_get",
    unit = "x"
)]
struct DocGetLiteVsSqlite;

#[flux::synthetic(
    id = "doc_query_origin_vs_sqlite",
    formula = "sqlite_doc_query / origin_doc_query",
    unit = "x"
)]
struct DocQueryOriginVsSqlite;

// ===========================================================================
// Main: no server needed (engine-level only)
// ===========================================================================

fn main() {
    if let Err(e) = fluxbench::run() {
        eprintln!("Error: {e}");
        std::process::exit(1);
    }
}
