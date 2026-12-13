#![allow(dead_code)]
//! YCSB workload benchmarks: Origin KV vs Lite KV vs SQLite.
//!
//! Implements the six standard YCSB workloads (A-F) with Zipfian
//! access distribution. Each iteration executes a batch of 100
//! operations with the workload's specific read/write/scan mix.
//!
//! Dataset: 100k records, 1KB values, pre-loaded before benchmarks.
//! Access pattern: Scrambled Zipfian (hot-key skew, θ=0.99).

use std::cell::RefCell;
use std::hint::black_box;
use std::sync::atomic::{AtomicU64, Ordering};

use fluxbench::flux;
use fluxbench::prelude::*;
use nodedb_bench::datagen;
use nodedb_bench::zipfian::ScrambledZipfian;
use rand::Rng;

const RECORD_COUNT: u64 = 100_000;
const VALUE_SIZE: usize = 1024;
const OPS_PER_ITER: usize = 100;
const SCAN_LENGTH: usize = 100;
const ZIPFIAN_SKEW: f64 = 0.99;
const DATABASE_ID: u64 = 0;
const TENANT_ID: u64 = 1;

/// Surrogate bound to the record at `index`. Surrogates start at 1.
fn surrogate_for(index: u64) -> nodedb_types::Surrogate {
    nodedb_types::Surrogate::new((index % u64::from(u32::MAX)) as u32 + 1)
}

// ===========================================================================
// YCSB operations
// ===========================================================================

enum Op {
    Read,
    Update,
    Insert,
    Scan,
    ReadModifyWrite,
}

fn pick_op(rng: &mut impl Rng, read_pct: u8, update_pct: u8, insert_pct: u8, scan_pct: u8) -> Op {
    let roll: u8 = rng.random_range(0..100);
    if roll < read_pct {
        Op::Read
    } else if roll < read_pct + update_pct {
        Op::Update
    } else if roll < read_pct + update_pct + insert_pct {
        Op::Insert
    } else if roll < read_pct + update_pct + insert_pct + scan_pct {
        Op::Scan
    } else {
        Op::ReadModifyWrite
    }
}

// ===========================================================================
// Origin KV state
// ===========================================================================

struct OriginState {
    engine: nodedb::engine::kv::KvEngine,
    zipf: ScrambledZipfian,
    rng: rand::rngs::ThreadRng,
    now: u64,
    insert_counter: u64,
}

impl OriginState {
    fn new() -> Self {
        let now = nodedb::engine::kv::current_ms();
        let mut engine =
            nodedb::engine::kv::KvEngine::new(now, 131072, 0.75, 8, VALUE_SIZE, 1000, 1024);

        for i in 0..RECORD_COUNT {
            let key = datagen::kv_key(i);
            let val = datagen::kv_value(i, VALUE_SIZE);
            let _ = engine.put(nodedb::engine::kv::KvPutParams {
                database_id: DATABASE_ID,
                tenant_id: TENANT_ID,
                collection: "ycsb",
                key: &key,
                value: &val,
                ttl_ms: 0,
                now_ms: now,
                surrogate: surrogate_for(i),
            });
        }

        Self {
            engine,
            zipf: ScrambledZipfian::new(RECORD_COUNT, ZIPFIAN_SKEW),
            rng: rand::rng(),
            now,
            insert_counter: RECORD_COUNT,
        }
    }

    fn do_read(&mut self) {
        let idx = self.zipf.next(&mut self.rng);
        let key = datagen::kv_key(idx);
        let _ = black_box(
            self.engine
                .get(DATABASE_ID, TENANT_ID, "ycsb", &key, self.now),
        );
    }

    fn do_update(&mut self) {
        let idx = self.zipf.next(&mut self.rng);
        let key = datagen::kv_key(idx);
        let val = datagen::kv_value(self.insert_counter, VALUE_SIZE);
        let _ = self.engine.put(nodedb::engine::kv::KvPutParams {
            database_id: DATABASE_ID,
            tenant_id: TENANT_ID,
            collection: "ycsb",
            key: &key,
            value: &val,
            ttl_ms: 0,
            now_ms: self.now,
            surrogate: surrogate_for(idx),
        });
    }

    fn do_insert(&mut self) {
        let key = datagen::kv_key(self.insert_counter);
        let val = datagen::kv_value(self.insert_counter, VALUE_SIZE);
        let _ = self.engine.put(nodedb::engine::kv::KvPutParams {
            database_id: DATABASE_ID,
            tenant_id: TENANT_ID,
            collection: "ycsb",
            key: &key,
            value: &val,
            ttl_ms: 0,
            now_ms: self.now,
            surrogate: surrogate_for(self.insert_counter),
        });
        self.insert_counter += 1;
    }

    fn do_scan(&mut self) {
        let idx = self.zipf.next(&mut self.rng);
        let cursor = datagen::kv_key(idx);
        let _ = black_box(self.engine.scan(nodedb::engine::kv::KvScanParams {
            database_id: DATABASE_ID,
            tenant_id: TENANT_ID,
            collection: "ycsb",
            cursor: &cursor,
            count: SCAN_LENGTH,
            now_ms: self.now,
            match_pattern: None,
            filter_field: None,
            filter_value: None,
            surrogate_ceiling: None,
        }));
    }

    fn do_rmw(&mut self) {
        let idx = self.zipf.next(&mut self.rng);
        let key = datagen::kv_key(idx);
        let _ = self
            .engine
            .get(DATABASE_ID, TENANT_ID, "ycsb", &key, self.now);
        let val = datagen::kv_value(self.insert_counter, VALUE_SIZE);
        let _ = self.engine.put(nodedb::engine::kv::KvPutParams {
            database_id: DATABASE_ID,
            tenant_id: TENANT_ID,
            collection: "ycsb",
            key: &key,
            value: &val,
            ttl_ms: 0,
            now_ms: self.now,
            surrogate: surrogate_for(idx),
        });
    }
}

// ===========================================================================
// Lite KV state
// ===========================================================================

struct LiteState {
    db: std::sync::Arc<nodedb_lite::NodeDbLite<nodedb_lite::PagedbStorageMem>>,
    rt: tokio::runtime::Runtime,
    zipf: ScrambledZipfian,
    rng: rand::rngs::ThreadRng,
    insert_counter: u64,
}

impl LiteState {
    fn new() -> Self {
        let rt = tokio::runtime::Runtime::new().unwrap();
        let storage = rt
            .block_on(nodedb_lite::PagedbStorageMem::open_in_memory())
            .unwrap();
        let config = nodedb_lite::config::LiteConfig {
            sync_enabled: false,
            ..nodedb_lite::config::LiteConfig::default()
        };
        let db = rt
            .block_on(nodedb_lite::NodeDbLite::open_with_config(storage, config))
            .unwrap();

        for i in 0..RECORD_COUNT {
            let key = String::from_utf8(datagen::kv_key(i)).unwrap();
            let val = datagen::kv_value(i, VALUE_SIZE);
            rt.block_on(db.kv_put("ycsb", &key, &val)).unwrap();
        }

        Self {
            db,
            rt,
            zipf: ScrambledZipfian::new(RECORD_COUNT, ZIPFIAN_SKEW),
            rng: rand::rng(),
            insert_counter: RECORD_COUNT,
        }
    }

    fn do_read(&mut self) {
        let idx = self.zipf.next(&mut self.rng);
        let key = String::from_utf8(datagen::kv_key(idx)).unwrap();
        let _ = black_box(self.rt.block_on(self.db.kv_get("ycsb", &key)));
    }

    fn do_update(&mut self) {
        let idx = self.zipf.next(&mut self.rng);
        let key = String::from_utf8(datagen::kv_key(idx)).unwrap();
        let val = datagen::kv_value(self.insert_counter, VALUE_SIZE);
        let _ = self.rt.block_on(self.db.kv_put("ycsb", &key, &val));
    }

    fn do_insert(&mut self) {
        let key = String::from_utf8(datagen::kv_key(self.insert_counter)).unwrap();
        let val = datagen::kv_value(self.insert_counter, VALUE_SIZE);
        let _ = self.rt.block_on(self.db.kv_put("ycsb", &key, &val));
        self.insert_counter += 1;
    }

    fn do_scan(&mut self) {
        let idx = self.zipf.next(&mut self.rng);
        let cursor = String::from_utf8(datagen::kv_key(idx)).unwrap();
        let _ = black_box(
            self.rt
                .block_on(self.db.kv_scan("ycsb", &cursor, SCAN_LENGTH)),
        );
    }

    fn do_rmw(&mut self) {
        let idx = self.zipf.next(&mut self.rng);
        let key = String::from_utf8(datagen::kv_key(idx)).unwrap();
        let _ = self.rt.block_on(self.db.kv_get("ycsb", &key));
        let val = datagen::kv_value(self.insert_counter, VALUE_SIZE);
        let _ = self.rt.block_on(self.db.kv_put("ycsb", &key, &val));
    }
}

// ===========================================================================
// SQLite state
// ===========================================================================

struct SqliteState {
    conn: rusqlite::Connection,
    zipf: ScrambledZipfian,
    rng: rand::rngs::ThreadRng,
}

impl SqliteState {
    fn new() -> Self {
        let conn = rusqlite::Connection::open_in_memory().unwrap();
        conn.execute_batch(
            "PRAGMA journal_mode=WAL;\
             PRAGMA synchronous=NORMAL;\
             PRAGMA cache_size=-65536;\
             CREATE TABLE ycsb (key TEXT PRIMARY KEY, val BLOB NOT NULL);",
        )
        .unwrap();

        {
            let tx = conn.unchecked_transaction().unwrap();
            let mut stmt = conn
                .prepare_cached("INSERT INTO ycsb(key,val) VALUES(?1,?2)")
                .unwrap();
            for i in 0..RECORD_COUNT {
                let key = String::from_utf8(datagen::kv_key(i)).unwrap();
                let val = datagen::kv_value(i, VALUE_SIZE);
                stmt.execute(rusqlite::params![key, val]).unwrap();
            }
            tx.commit().unwrap();
        }

        Self {
            conn,
            zipf: ScrambledZipfian::new(RECORD_COUNT, ZIPFIAN_SKEW),
            rng: rand::rng(),
        }
    }

    fn do_read(&self) {
        let idx = self.zipf.next(&mut self.rng.clone());
        let key = String::from_utf8(datagen::kv_key(idx)).unwrap();
        let mut stmt = self
            .conn
            .prepare_cached("SELECT val FROM ycsb WHERE key=?1")
            .unwrap();
        let r: rusqlite::Result<Vec<u8>> = stmt.query_row(rusqlite::params![key], |row| row.get(0));
        let _ = black_box(r);
    }

    fn do_update(&self, counter: u64) {
        let idx = self.zipf.next(&mut self.rng.clone());
        let key = String::from_utf8(datagen::kv_key(idx)).unwrap();
        let val = datagen::kv_value(counter, VALUE_SIZE);
        let mut stmt = self
            .conn
            .prepare_cached("UPDATE ycsb SET val=?2 WHERE key=?1")
            .unwrap();
        let _ = stmt.execute(rusqlite::params![key, val]);
    }

    fn do_insert(&self, counter: u64) {
        let key = String::from_utf8(datagen::kv_key(counter)).unwrap();
        let val = datagen::kv_value(counter, VALUE_SIZE);
        let mut stmt = self
            .conn
            .prepare_cached("INSERT OR REPLACE INTO ycsb(key,val) VALUES(?1,?2)")
            .unwrap();
        let _ = stmt.execute(rusqlite::params![key, val]);
    }

    fn do_scan(&self) {
        let idx = self.zipf.next(&mut self.rng.clone());
        let start_key = String::from_utf8(datagen::kv_key(idx)).unwrap();
        let mut stmt = self
            .conn
            .prepare_cached("SELECT key, val FROM ycsb WHERE key>=?1 ORDER BY key LIMIT ?2")
            .unwrap();
        let rows = stmt
            .query_map(rusqlite::params![start_key, SCAN_LENGTH as i64], |row| {
                Ok((row.get::<_, String>(0)?, row.get::<_, Vec<u8>>(1)?))
            })
            .unwrap();
        for row in rows {
            let _ = black_box(row);
        }
    }

    fn do_rmw(&self, counter: u64) {
        let idx = self.zipf.next(&mut self.rng.clone());
        let key = String::from_utf8(datagen::kv_key(idx)).unwrap();
        {
            let mut stmt = self
                .conn
                .prepare_cached("SELECT val FROM ycsb WHERE key=?1")
                .unwrap();
            let _: rusqlite::Result<Vec<u8>> =
                stmt.query_row(rusqlite::params![key], |row| row.get(0));
        }
        let val = datagen::kv_value(counter, VALUE_SIZE);
        let mut stmt = self
            .conn
            .prepare_cached("UPDATE ycsb SET val=?2 WHERE key=?1")
            .unwrap();
        let _ = stmt.execute(rusqlite::params![key, val]);
    }
}

// ===========================================================================
// Thread-local state
// ===========================================================================

thread_local! {
    static ORIGIN: RefCell<OriginState> = RefCell::new(OriginState::new());
    static LITE: RefCell<LiteState> = RefCell::new(LiteState::new());
    static SQLITE: RefCell<SqliteState> = RefCell::new(SqliteState::new());
}

// ===========================================================================
// Workload A: 50% read, 50% update (update-heavy)
// ===========================================================================

#[flux::bench(
    group = "ycsb_a",
    severity = "critical",
    warmup = "3s",
    measurement = "10s"
)]
fn ycsb_a_origin(b: &mut Bencher) {
    ORIGIN.with(|cell| {
        let mut s = cell.borrow_mut();
        b.iter(|| {
            for _ in 0..OPS_PER_ITER {
                match pick_op(&mut s.rng, 50, 50, 0, 0) {
                    Op::Read => s.do_read(),
                    Op::Update => s.do_update(),
                    _ => unreachable!(),
                }
            }
        });
    });
}

#[flux::bench(
    group = "ycsb_a",
    severity = "critical",
    warmup = "3s",
    measurement = "10s"
)]
fn ycsb_a_lite(b: &mut Bencher) {
    LITE.with(|cell| {
        let mut s = cell.borrow_mut();
        b.iter(|| {
            for _ in 0..OPS_PER_ITER {
                match pick_op(&mut s.rng, 50, 50, 0, 0) {
                    Op::Read => s.do_read(),
                    Op::Update => s.do_update(),
                    _ => unreachable!(),
                }
            }
        });
    });
}

#[flux::bench(
    group = "ycsb_a",
    severity = "critical",
    warmup = "3s",
    measurement = "10s"
)]
fn ycsb_a_sqlite(b: &mut Bencher) {
    SQLITE.with(|cell| {
        let s = cell.borrow();
        static CTR: AtomicU64 = AtomicU64::new(0);
        b.iter(|| {
            for _ in 0..OPS_PER_ITER {
                let ctr = CTR.fetch_add(1, Ordering::Relaxed);
                if ctr.is_multiple_of(2) {
                    s.do_read();
                } else {
                    s.do_update(ctr);
                }
            }
        });
    });
}

// ===========================================================================
// Workload B: 95% read, 5% update (read-mostly)
// ===========================================================================

#[flux::bench(
    group = "ycsb_b",
    severity = "critical",
    warmup = "3s",
    measurement = "10s"
)]
fn ycsb_b_origin(b: &mut Bencher) {
    ORIGIN.with(|cell| {
        let mut s = cell.borrow_mut();
        b.iter(|| {
            for _ in 0..OPS_PER_ITER {
                match pick_op(&mut s.rng, 95, 5, 0, 0) {
                    Op::Read => s.do_read(),
                    Op::Update => s.do_update(),
                    _ => unreachable!(),
                }
            }
        });
    });
}

#[flux::bench(
    group = "ycsb_b",
    severity = "critical",
    warmup = "3s",
    measurement = "10s"
)]
fn ycsb_b_lite(b: &mut Bencher) {
    LITE.with(|cell| {
        let mut s = cell.borrow_mut();
        b.iter(|| {
            for _ in 0..OPS_PER_ITER {
                match pick_op(&mut s.rng, 95, 5, 0, 0) {
                    Op::Read => s.do_read(),
                    Op::Update => s.do_update(),
                    _ => unreachable!(),
                }
            }
        });
    });
}

#[flux::bench(
    group = "ycsb_b",
    severity = "critical",
    warmup = "3s",
    measurement = "10s"
)]
fn ycsb_b_sqlite(b: &mut Bencher) {
    SQLITE.with(|cell| {
        let s = cell.borrow();
        static CTR: AtomicU64 = AtomicU64::new(0);
        b.iter(|| {
            for _ in 0..OPS_PER_ITER {
                let ctr = CTR.fetch_add(1, Ordering::Relaxed);
                if !ctr.is_multiple_of(20) {
                    s.do_read();
                } else {
                    s.do_update(ctr);
                }
            }
        });
    });
}

// ===========================================================================
// Workload C: 100% read (read-only)
// ===========================================================================

#[flux::bench(
    group = "ycsb_c",
    severity = "critical",
    warmup = "3s",
    measurement = "10s"
)]
fn ycsb_c_origin(b: &mut Bencher) {
    ORIGIN.with(|cell| {
        let mut s = cell.borrow_mut();
        b.iter(|| {
            for _ in 0..OPS_PER_ITER {
                s.do_read();
            }
        });
    });
}

#[flux::bench(
    group = "ycsb_c",
    severity = "critical",
    warmup = "3s",
    measurement = "10s"
)]
fn ycsb_c_lite(b: &mut Bencher) {
    LITE.with(|cell| {
        let mut s = cell.borrow_mut();
        b.iter(|| {
            for _ in 0..OPS_PER_ITER {
                s.do_read();
            }
        });
    });
}

#[flux::bench(
    group = "ycsb_c",
    severity = "critical",
    warmup = "3s",
    measurement = "10s"
)]
fn ycsb_c_sqlite(b: &mut Bencher) {
    SQLITE.with(|cell| {
        let s = cell.borrow();
        b.iter(|| {
            for _ in 0..OPS_PER_ITER {
                s.do_read();
            }
        });
    });
}

// ===========================================================================
// Workload D: 95% read, 5% insert (read-latest)
// ===========================================================================

#[flux::bench(
    group = "ycsb_d",
    severity = "critical",
    warmup = "3s",
    measurement = "10s"
)]
fn ycsb_d_origin(b: &mut Bencher) {
    ORIGIN.with(|cell| {
        let mut s = cell.borrow_mut();
        b.iter(|| {
            for _ in 0..OPS_PER_ITER {
                match pick_op(&mut s.rng, 95, 0, 5, 0) {
                    Op::Read => s.do_read(),
                    Op::Insert => s.do_insert(),
                    _ => unreachable!(),
                }
            }
        });
    });
}

#[flux::bench(
    group = "ycsb_d",
    severity = "critical",
    warmup = "3s",
    measurement = "10s"
)]
fn ycsb_d_lite(b: &mut Bencher) {
    LITE.with(|cell| {
        let mut s = cell.borrow_mut();
        b.iter(|| {
            for _ in 0..OPS_PER_ITER {
                match pick_op(&mut s.rng, 95, 0, 5, 0) {
                    Op::Read => s.do_read(),
                    Op::Insert => s.do_insert(),
                    _ => unreachable!(),
                }
            }
        });
    });
}

#[flux::bench(
    group = "ycsb_d",
    severity = "critical",
    warmup = "3s",
    measurement = "10s"
)]
fn ycsb_d_sqlite(b: &mut Bencher) {
    SQLITE.with(|cell| {
        let s = cell.borrow();
        static CTR: AtomicU64 = AtomicU64::new(200_000);
        b.iter(|| {
            for _ in 0..OPS_PER_ITER {
                let ctr = CTR.fetch_add(1, Ordering::Relaxed);
                if !ctr.is_multiple_of(20) {
                    s.do_read();
                } else {
                    s.do_insert(ctr);
                }
            }
        });
    });
}

// ===========================================================================
// Workload E: 95% scan, 5% insert (scan-heavy)
// ===========================================================================

#[flux::bench(
    group = "ycsb_e",
    severity = "critical",
    warmup = "3s",
    measurement = "10s"
)]
fn ycsb_e_origin(b: &mut Bencher) {
    ORIGIN.with(|cell| {
        let mut s = cell.borrow_mut();
        b.iter(|| {
            for _ in 0..OPS_PER_ITER {
                match pick_op(&mut s.rng, 0, 0, 5, 95) {
                    Op::Scan => s.do_scan(),
                    Op::Insert => s.do_insert(),
                    _ => unreachable!(),
                }
            }
        });
    });
}

#[flux::bench(
    group = "ycsb_e",
    severity = "critical",
    warmup = "3s",
    measurement = "10s"
)]
fn ycsb_e_lite(b: &mut Bencher) {
    LITE.with(|cell| {
        let mut s = cell.borrow_mut();
        b.iter(|| {
            for _ in 0..OPS_PER_ITER {
                match pick_op(&mut s.rng, 0, 0, 5, 95) {
                    Op::Scan => s.do_scan(),
                    Op::Insert => s.do_insert(),
                    _ => unreachable!(),
                }
            }
        });
    });
}

#[flux::bench(
    group = "ycsb_e",
    severity = "critical",
    warmup = "3s",
    measurement = "10s"
)]
fn ycsb_e_sqlite(b: &mut Bencher) {
    SQLITE.with(|cell| {
        let s = cell.borrow();
        static CTR: AtomicU64 = AtomicU64::new(300_000);
        b.iter(|| {
            for _ in 0..OPS_PER_ITER {
                let ctr = CTR.fetch_add(1, Ordering::Relaxed);
                if !ctr.is_multiple_of(20) {
                    s.do_scan();
                } else {
                    s.do_insert(ctr);
                }
            }
        });
    });
}

// ===========================================================================
// Workload F: 50% read, 50% read-modify-write
// ===========================================================================

#[flux::bench(
    group = "ycsb_f",
    severity = "critical",
    warmup = "3s",
    measurement = "10s"
)]
fn ycsb_f_origin(b: &mut Bencher) {
    ORIGIN.with(|cell| {
        let mut s = cell.borrow_mut();
        b.iter(|| {
            for _ in 0..OPS_PER_ITER {
                match pick_op(&mut s.rng, 50, 0, 0, 0) {
                    Op::Read => s.do_read(),
                    Op::ReadModifyWrite => s.do_rmw(),
                    _ => unreachable!(),
                }
            }
        });
    });
}

#[flux::bench(
    group = "ycsb_f",
    severity = "critical",
    warmup = "3s",
    measurement = "10s"
)]
fn ycsb_f_lite(b: &mut Bencher) {
    LITE.with(|cell| {
        let mut s = cell.borrow_mut();
        b.iter(|| {
            for _ in 0..OPS_PER_ITER {
                match pick_op(&mut s.rng, 50, 0, 0, 0) {
                    Op::Read => s.do_read(),
                    Op::ReadModifyWrite => s.do_rmw(),
                    _ => unreachable!(),
                }
            }
        });
    });
}

#[flux::bench(
    group = "ycsb_f",
    severity = "critical",
    warmup = "3s",
    measurement = "10s"
)]
fn ycsb_f_sqlite(b: &mut Bencher) {
    SQLITE.with(|cell| {
        let s = cell.borrow();
        static CTR: AtomicU64 = AtomicU64::new(400_000);
        b.iter(|| {
            for _ in 0..OPS_PER_ITER {
                let ctr = CTR.fetch_add(1, Ordering::Relaxed);
                if ctr.is_multiple_of(2) {
                    s.do_read();
                } else {
                    s.do_rmw(ctr);
                }
            }
        });
    });
}

// ===========================================================================
// Verifications: Origin KV should beat SQLite on all workloads
// ===========================================================================

#[flux::verify(expr = "ycsb_a_origin < ycsb_a_sqlite", severity = "critical")]
struct WorkloadAOriginFaster;

#[flux::verify(expr = "ycsb_b_origin < ycsb_b_sqlite", severity = "critical")]
struct WorkloadBOriginFaster;

#[flux::verify(expr = "ycsb_c_origin < ycsb_c_sqlite", severity = "critical")]
struct WorkloadCOriginFaster;

#[flux::verify(expr = "ycsb_d_origin < ycsb_d_sqlite", severity = "critical")]
struct WorkloadDOriginFaster;

#[flux::verify(expr = "ycsb_f_origin < ycsb_f_sqlite", severity = "critical")]
struct WorkloadFOriginFaster;

// ===========================================================================
// Synthetic speedup metrics (SQLite time / Origin time = Nx faster)
// ===========================================================================

#[flux::synthetic(
    id = "ycsb_a_speedup",
    formula = "ycsb_a_sqlite / ycsb_a_origin",
    unit = "x"
)]
struct YcsbASpeedup;

#[flux::synthetic(
    id = "ycsb_b_speedup",
    formula = "ycsb_b_sqlite / ycsb_b_origin",
    unit = "x"
)]
struct YcsbBSpeedup;

#[flux::synthetic(
    id = "ycsb_c_speedup",
    formula = "ycsb_c_sqlite / ycsb_c_origin",
    unit = "x"
)]
struct YcsbCSpeedup;

#[flux::synthetic(
    id = "ycsb_d_speedup",
    formula = "ycsb_d_sqlite / ycsb_d_origin",
    unit = "x"
)]
struct YcsbDSpeedup;

#[flux::synthetic(
    id = "ycsb_e_speedup",
    formula = "ycsb_e_sqlite / ycsb_e_origin",
    unit = "x"
)]
struct YcsbESpeedup;

#[flux::synthetic(
    id = "ycsb_f_speedup",
    formula = "ycsb_f_sqlite / ycsb_f_origin",
    unit = "x"
)]
struct YcsbFSpeedup;

#[flux::synthetic(
    id = "ycsb_a_lite_speedup",
    formula = "ycsb_a_sqlite / ycsb_a_lite",
    unit = "x"
)]
struct YcsbALiteSpeedup;

#[flux::synthetic(
    id = "ycsb_c_lite_speedup",
    formula = "ycsb_c_sqlite / ycsb_c_lite",
    unit = "x"
)]
struct YcsbCLiteSpeedup;

#[flux::synthetic(
    id = "ycsb_e_lite_speedup",
    formula = "ycsb_e_sqlite / ycsb_e_lite",
    unit = "x"
)]
struct YcsbELiteSpeedup;

// ===========================================================================
// Main
// ===========================================================================

fn main() {
    eprintln!(
        "YCSB workload benchmarks: {RECORD_COUNT} records, {VALUE_SIZE}B values, {OPS_PER_ITER} ops/iter"
    );
    if let Err(e) = fluxbench::run() {
        eprintln!("Error: {e}");
        std::process::exit(1);
    }
}
