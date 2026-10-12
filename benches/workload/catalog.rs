#![allow(dead_code, unsafe_code)]
//! Product catalog benchmarks: Origin Document vs SQLite JSON.
//!
//! Simulates an e-commerce catalog workload: read-heavy with
//! filtered queries (browse by category), point lookups (product page),
//! and mixed CRUD (admin updates). Tests document engines with
//! secondary indexes and JSON field extraction.
//!
//! Dataset: 50k product documents, ~2KB each, indexed on category.

use std::cell::RefCell;
use std::hint::black_box;

use fluxbench::flux;
use fluxbench::prelude::*;
use nodedb::engine::document::store::StorageKey;
use nodedb_bench::datagen;
use nodedb_bench::zipfian::ScrambledZipfian;
use rand::Rng;

const PRODUCT_COUNT: u64 = 50_000;
const OPS_PER_ITER: usize = 50;
const ZIPFIAN_SKEW: f64 = 0.99;
const DATABASE_ID: u64 = 0;
const TENANT_ID: u64 = 1;

/// Storage key for the product at `index`. Surrogates start at 1.
fn storage_key_for(index: u64) -> StorageKey {
    StorageKey::for_surrogate(nodedb_types::Surrogate::new(index as u32 + 1))
}

static CATEGORIES: &[&str] = &[
    "electronics",
    "clothing",
    "home",
    "sports",
    "books",
    "toys",
    "food",
    "automotive",
];

// ===========================================================================
// Origin DocumentEngine state
// ===========================================================================

struct OriginCatalog {
    sparse: nodedb::engine::sparse::btree::SparseEngine,
    ids: Vec<StorageKey>,
    _dir: tempfile::TempDir,
    zipf: ScrambledZipfian,
    rng: rand::rngs::ThreadRng,
    insert_counter: u64,
}

impl OriginCatalog {
    fn new() -> Self {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("catalog.redb");
        let sparse = nodedb::engine::sparse::btree::SparseEngine::open(&path).unwrap();

        let ids: Vec<StorageKey> = (0..PRODUCT_COUNT).map(storage_key_for).collect();

        // Build DocumentEngine for setup with indexes.
        {
            let mut doc_engine = nodedb::engine::document::store::DocumentEngine::new(
                &sparse,
                DATABASE_ID,
                TENANT_ID,
            );
            let config = nodedb::engine::document::store::CollectionConfig::new("products")
                .with_index("category");
            doc_engine.register_collection(config);

            for (i, id) in ids.iter().enumerate() {
                let doc = datagen::catalog_document(i as u64);
                doc_engine.put("products", id, &doc).unwrap();
            }
        }

        Self {
            sparse,
            ids,
            _dir: dir,
            zipf: ScrambledZipfian::new(PRODUCT_COUNT, ZIPFIAN_SKEW),
            rng: rand::rng(),
            insert_counter: PRODUCT_COUNT,
        }
    }

    fn engine(&self) -> nodedb::engine::document::store::DocumentEngine<'_> {
        let mut e = nodedb::engine::document::store::DocumentEngine::new(
            &self.sparse,
            DATABASE_ID,
            TENANT_ID,
        );
        let config = nodedb::engine::document::store::CollectionConfig::new("products")
            .with_index("category");
        e.register_collection(config);
        e
    }

    fn do_point_read(&mut self) {
        let idx = self.zipf.next(&mut self.rng) as usize;
        let id = &self.ids[idx % self.ids.len()];
        let engine = self.engine();
        let _ = black_box(engine.get("products", id));
    }

    fn do_browse(&mut self) {
        let cat = CATEGORIES[self.rng.random_range(0..CATEGORIES.len())];
        let engine = self.engine();
        let _ = black_box(engine.index_lookup("products", "category", cat, false));
    }

    fn do_update(&mut self) {
        let idx = self.zipf.next(&mut self.rng) as usize;
        let id = &self.ids[idx % self.ids.len()];
        let doc = datagen::catalog_document(self.insert_counter);
        let engine = self.engine();
        let _ = engine.put("products", id, &doc);
    }

    fn do_insert(&mut self) {
        let id = storage_key_for(self.insert_counter);
        let doc = datagen::catalog_document(self.insert_counter);
        let engine = self.engine();
        let _ = engine.put("products", &id, &doc);
        self.insert_counter += 1;
    }
}

// ===========================================================================
// SQLite JSON state
// ===========================================================================

struct SqliteCatalog {
    conn: rusqlite::Connection,
    ids: Vec<String>,
    zipf: ScrambledZipfian,
    rng: rand::rngs::ThreadRng,
    insert_counter: u64,
}

impl SqliteCatalog {
    fn new() -> Self {
        let conn = rusqlite::Connection::open_in_memory().unwrap();
        conn.execute_batch(
            "PRAGMA journal_mode=WAL;\
             PRAGMA synchronous=NORMAL;\
             PRAGMA cache_size=-65536;\
             CREATE TABLE products (\
                 id TEXT PRIMARY KEY,\
                 data TEXT NOT NULL\
             );\
             CREATE INDEX idx_category ON products(json_extract(data, '$.category'));",
        )
        .unwrap();

        let ids: Vec<String> = (0..PRODUCT_COUNT).map(|i| format!("prod:{i:06}")).collect();
        {
            let tx = conn.unchecked_transaction().unwrap();
            let mut stmt = conn
                .prepare_cached("INSERT INTO products(id,data) VALUES(?1,?2)")
                .unwrap();
            for (i, id) in ids.iter().enumerate() {
                let doc = datagen::catalog_document(i as u64);
                stmt.execute(rusqlite::params![id, doc.to_string()])
                    .unwrap();
            }
            tx.commit().unwrap();
        }

        Self {
            conn,
            ids,
            zipf: ScrambledZipfian::new(PRODUCT_COUNT, ZIPFIAN_SKEW),
            rng: rand::rng(),
            insert_counter: PRODUCT_COUNT,
        }
    }
}

thread_local! {
    static ORIGIN: RefCell<OriginCatalog> = RefCell::new(OriginCatalog::new());
    static SQLITE: RefCell<SqliteCatalog> = RefCell::new(SqliteCatalog::new());
}

// ===========================================================================
// Point read: get product by ID
// ===========================================================================

#[flux::bench(
    group = "catalog_point_read",
    severity = "critical",
    warmup = "3s",
    measurement = "10s"
)]
fn catalog_read_origin(b: &mut Bencher) {
    ORIGIN.with(|cell| {
        let mut s = cell.borrow_mut();
        b.iter(|| {
            for _ in 0..OPS_PER_ITER {
                s.do_point_read();
            }
        });
    });
}

#[flux::bench(
    group = "catalog_point_read",
    severity = "critical",
    warmup = "3s",
    measurement = "10s"
)]
fn catalog_read_sqlite(b: &mut Bencher) {
    SQLITE.with(|cell| {
        let s = cell.borrow();
        let mut stmt = s
            .conn
            .prepare_cached("SELECT data FROM products WHERE id=?1")
            .unwrap();
        static mut I: usize = 0;
        b.iter(|| {
            for _ in 0..OPS_PER_ITER {
                let idx = unsafe { I } % s.ids.len();
                let id = &s.ids[idx];
                let r: rusqlite::Result<String> =
                    stmt.query_row(rusqlite::params![id], |row| row.get(0));
                let _ = black_box(r);
                unsafe { I += 1 };
            }
        });
    });
}

// ===========================================================================
// Browse: 95% category index lookup, 5% insert (e-commerce browsing)
// ===========================================================================

#[flux::bench(
    group = "catalog_browse",
    severity = "critical",
    warmup = "3s",
    measurement = "10s"
)]
fn catalog_browse_origin(b: &mut Bencher) {
    ORIGIN.with(|cell| {
        let mut s = cell.borrow_mut();
        b.iter(|| {
            for i in 0..OPS_PER_ITER {
                if i % 20 == 0 {
                    s.do_insert();
                } else {
                    s.do_browse();
                }
            }
        });
    });
}

#[flux::bench(
    group = "catalog_browse",
    severity = "critical",
    warmup = "3s",
    measurement = "10s"
)]
fn catalog_browse_sqlite(b: &mut Bencher) {
    SQLITE.with(|cell| {
        let s = cell.borrow();
        let mut browse_stmt = s
            .conn
            .prepare_cached(
                "SELECT id FROM products WHERE json_extract(data,'$.category')=?1 LIMIT 50",
            )
            .unwrap();
        let mut insert_stmt = s
            .conn
            .prepare_cached("INSERT OR REPLACE INTO products(id,data) VALUES(?1,?2)")
            .unwrap();
        static mut CTR: u64 = 100_000;
        b.iter(|| {
            for i in 0..OPS_PER_ITER {
                if i % 20 == 0 {
                    let ctr = unsafe { CTR };
                    let id = format!("prod:{ctr:06}");
                    let doc = datagen::catalog_document(ctr);
                    let _ = insert_stmt.execute(rusqlite::params![id, doc.to_string()]);
                    unsafe { CTR += 1 };
                } else {
                    let cat = CATEGORIES[i % CATEGORIES.len()];
                    let rows = browse_stmt
                        .query_map(rusqlite::params![cat], |row| row.get::<_, String>(0))
                        .unwrap();
                    for row in rows {
                        let _ = black_box(row);
                    }
                }
            }
        });
    });
}

// ===========================================================================
// Mixed CRUD: 70% read, 20% update, 10% insert
// ===========================================================================

#[flux::bench(
    group = "catalog_mixed",
    severity = "critical",
    warmup = "3s",
    measurement = "10s"
)]
fn catalog_mixed_origin(b: &mut Bencher) {
    ORIGIN.with(|cell| {
        let mut s = cell.borrow_mut();
        b.iter(|| {
            for i in 0..OPS_PER_ITER {
                let bucket = i % 10;
                if bucket < 7 {
                    s.do_point_read();
                } else if bucket < 9 {
                    s.do_update();
                } else {
                    s.do_insert();
                }
            }
        });
    });
}

#[flux::bench(
    group = "catalog_mixed",
    severity = "critical",
    warmup = "3s",
    measurement = "10s"
)]
fn catalog_mixed_sqlite(b: &mut Bencher) {
    SQLITE.with(|cell| {
        let s = cell.borrow();
        let mut read_stmt = s
            .conn
            .prepare_cached("SELECT data FROM products WHERE id=?1")
            .unwrap();
        let mut upsert_stmt = s
            .conn
            .prepare_cached("INSERT OR REPLACE INTO products(id,data) VALUES(?1,?2)")
            .unwrap();
        static mut I: usize = 0;
        static mut CTR: u64 = 200_000;
        b.iter(|| {
            for _ in 0..OPS_PER_ITER {
                let idx = unsafe { I };
                let bucket = idx % 10;
                if bucket < 7 {
                    // Read.
                    let id = &s.ids[idx % s.ids.len()];
                    let r: rusqlite::Result<String> =
                        read_stmt.query_row(rusqlite::params![id], |row| row.get(0));
                    let _ = black_box(r);
                } else if bucket < 9 {
                    // Update.
                    let id = &s.ids[idx % s.ids.len()];
                    let doc = datagen::catalog_document(unsafe { CTR });
                    let _ = upsert_stmt.execute(rusqlite::params![id, doc.to_string()]);
                } else {
                    // Insert.
                    let ctr = unsafe { CTR };
                    let id = format!("prod:{ctr:06}");
                    let doc = datagen::catalog_document(ctr);
                    let _ = upsert_stmt.execute(rusqlite::params![id, doc.to_string()]);
                    unsafe { CTR += 1 };
                }
                unsafe { I += 1 };
            }
        });
    });
}

// ===========================================================================
// Verifications
// ===========================================================================

#[flux::verify(
    expr = "catalog_read_origin < catalog_read_sqlite",
    severity = "critical"
)]
struct PointReadOriginFaster;

#[flux::verify(
    expr = "catalog_mixed_origin < catalog_mixed_sqlite",
    severity = "critical"
)]
struct MixedOriginFaster;

// ===========================================================================
// Synthetic speedup metrics
// ===========================================================================

#[flux::synthetic(
    id = "catalog_read_speedup",
    formula = "catalog_read_sqlite / catalog_read_origin",
    unit = "x"
)]
struct CatalogReadSpeedup;

#[flux::synthetic(
    id = "catalog_browse_speedup",
    formula = "catalog_browse_sqlite / catalog_browse_origin",
    unit = "x"
)]
struct CatalogBrowseSpeedup;

#[flux::synthetic(
    id = "catalog_mixed_speedup",
    formula = "catalog_mixed_sqlite / catalog_mixed_origin",
    unit = "x"
)]
struct CatalogMixedSpeedup;

// ===========================================================================
// Main
// ===========================================================================

fn main() {
    eprintln!("Catalog benchmarks: {PRODUCT_COUNT} products, {OPS_PER_ITER} ops/iter");
    fluxbench::run().unwrap();
}
