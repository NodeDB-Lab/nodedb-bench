#![allow(dead_code)]
//! FieldIndex structural index benchmarks: indexed vs sequential scan.
//! Groups: field_index_build, field_index_lookup, field_index_multi_lookup,
//!         sidecar_build, sidecar_lookup.

use std::cell::RefCell;
use std::hint::black_box;

use fluxbench::flux;
use fluxbench::prelude::*;
use nodedb_query::msgpack_scan::{FieldIndex, build_sidecar, extract_field, sidecar_lookup};

fn build_doc(n: usize) -> Vec<u8> {
    let mut map = serde_json::Map::new();
    for i in 0..n {
        map.insert(
            format!("field_{i:03}"),
            serde_json::json!(format!("value_{i}")),
        );
    }
    nodedb_types::json_msgpack::json_to_msgpack(&serde_json::Value::Object(map))
        .expect("encode doc")
}

struct DocState {
    raw: Vec<u8>,
    sidecar: Vec<u8>,
}

impl DocState {
    fn new(n: usize) -> Self {
        let raw = build_doc(n);
        let sidecar = build_sidecar(&raw).expect("build_sidecar");
        Self { raw, sidecar }
    }
}

thread_local! {
    static DOC_10:  RefCell<DocState> = RefCell::new(DocState::new(10));
    static DOC_50:  RefCell<DocState> = RefCell::new(DocState::new(50));
    static DOC_200: RefCell<DocState> = RefCell::new(DocState::new(200));
}

// ── field_index_build ────────────────────────────────────────────────────────

#[flux::bench(group = "field_index_build", severity = "critical")]
fn build_10_fields(b: &mut Bencher) {
    DOC_10.with(|c| {
        let s = c.borrow();
        b.iter(|| black_box(FieldIndex::build(&s.raw, 0)));
    });
}

#[flux::bench(group = "field_index_build", severity = "critical")]
fn build_50_fields(b: &mut Bencher) {
    DOC_50.with(|c| {
        let s = c.borrow();
        b.iter(|| black_box(FieldIndex::build(&s.raw, 0)));
    });
}

#[flux::bench(group = "field_index_build", severity = "critical")]
fn build_200_fields(b: &mut Bencher) {
    DOC_200.with(|c| {
        let s = c.borrow();
        b.iter(|| black_box(FieldIndex::build(&s.raw, 0)));
    });
}

// ── field_index_lookup (single field) ───────────────────────────────────────

#[flux::bench(group = "field_index_lookup_10", severity = "critical")]
fn indexed_lookup_10(b: &mut Bencher) {
    DOC_10.with(|c| {
        let s = c.borrow();
        let idx = FieldIndex::build(&s.raw, 0).expect("build");
        b.iter(|| black_box(idx.get("field_005")));
    });
}
#[flux::bench(group = "field_index_lookup_10")]
fn sequential_lookup_10(b: &mut Bencher) {
    DOC_10.with(|c| {
        let s = c.borrow();
        b.iter(|| black_box(extract_field(&s.raw, 0, "field_005")));
    });
}

#[flux::bench(group = "field_index_lookup_50", severity = "critical")]
fn indexed_lookup_50(b: &mut Bencher) {
    DOC_50.with(|c| {
        let s = c.borrow();
        let idx = FieldIndex::build(&s.raw, 0).expect("build");
        b.iter(|| black_box(idx.get("field_025")));
    });
}
#[flux::bench(group = "field_index_lookup_50")]
fn sequential_lookup_50(b: &mut Bencher) {
    DOC_50.with(|c| {
        let s = c.borrow();
        b.iter(|| black_box(extract_field(&s.raw, 0, "field_025")));
    });
}

#[flux::bench(group = "field_index_lookup_200", severity = "critical")]
fn indexed_lookup_200(b: &mut Bencher) {
    DOC_200.with(|c| {
        let s = c.borrow();
        let idx = FieldIndex::build(&s.raw, 0).expect("build");
        b.iter(|| black_box(idx.get("field_100")));
    });
}
#[flux::bench(group = "field_index_lookup_200")]
fn sequential_lookup_200(b: &mut Bencher) {
    DOC_200.with(|c| {
        let s = c.borrow();
        b.iter(|| black_box(extract_field(&s.raw, 0, "field_100")));
    });
}

// ── field_index_multi_lookup (5 fields) ──────────────────────────────────────

const F10: [&str; 5] = [
    "field_000",
    "field_002",
    "field_004",
    "field_006",
    "field_008",
];
const F50: [&str; 5] = [
    "field_000",
    "field_010",
    "field_020",
    "field_030",
    "field_040",
];
const F200: [&str; 5] = [
    "field_000",
    "field_040",
    "field_080",
    "field_120",
    "field_160",
];

#[flux::bench(group = "field_index_multi_lookup_10", severity = "critical")]
fn indexed_multi_10(b: &mut Bencher) {
    DOC_10.with(|c| {
        let s = c.borrow();
        let idx = FieldIndex::build(&s.raw, 0).expect("build");
        b.iter(|| {
            for f in F10 {
                black_box(idx.get(f));
            }
        });
    });
}
#[flux::bench(group = "field_index_multi_lookup_10")]
fn sequential_multi_10(b: &mut Bencher) {
    DOC_10.with(|c| {
        let s = c.borrow();
        b.iter(|| {
            for f in F10 {
                black_box(extract_field(&s.raw, 0, f));
            }
        });
    });
}

#[flux::bench(group = "field_index_multi_lookup_50", severity = "critical")]
fn indexed_multi_50(b: &mut Bencher) {
    DOC_50.with(|c| {
        let s = c.borrow();
        let idx = FieldIndex::build(&s.raw, 0).expect("build");
        b.iter(|| {
            for f in F50 {
                black_box(idx.get(f));
            }
        });
    });
}
#[flux::bench(group = "field_index_multi_lookup_50")]
fn sequential_multi_50(b: &mut Bencher) {
    DOC_50.with(|c| {
        let s = c.borrow();
        b.iter(|| {
            for f in F50 {
                black_box(extract_field(&s.raw, 0, f));
            }
        });
    });
}

#[flux::bench(group = "field_index_multi_lookup_200", severity = "critical")]
fn indexed_multi_200(b: &mut Bencher) {
    DOC_200.with(|c| {
        let s = c.borrow();
        let idx = FieldIndex::build(&s.raw, 0).expect("build");
        b.iter(|| {
            for f in F200 {
                black_box(idx.get(f));
            }
        });
    });
}
#[flux::bench(group = "field_index_multi_lookup_200")]
fn sequential_multi_200(b: &mut Bencher) {
    DOC_200.with(|c| {
        let s = c.borrow();
        b.iter(|| {
            for f in F200 {
                black_box(extract_field(&s.raw, 0, f));
            }
        });
    });
}

// ── sidecar_build ────────────────────────────────────────────────────────────

#[flux::bench(group = "sidecar_build", severity = "critical")]
fn sidecar_build_10(b: &mut Bencher) {
    DOC_10.with(|c| {
        let s = c.borrow();
        b.iter(|| black_box(build_sidecar(&s.raw)));
    });
}
#[flux::bench(group = "sidecar_build", severity = "critical")]
fn sidecar_build_50(b: &mut Bencher) {
    DOC_50.with(|c| {
        let s = c.borrow();
        b.iter(|| black_box(build_sidecar(&s.raw)));
    });
}
#[flux::bench(group = "sidecar_build", severity = "critical")]
fn sidecar_build_200(b: &mut Bencher) {
    DOC_200.with(|c| {
        let s = c.borrow();
        b.iter(|| black_box(build_sidecar(&s.raw)));
    });
}

// ── sidecar_lookup ───────────────────────────────────────────────────────────

#[flux::bench(group = "sidecar_lookup_50", severity = "critical")]
fn sidecar_get_50(b: &mut Bencher) {
    DOC_50.with(|c| {
        let s = c.borrow();
        b.iter(|| black_box(sidecar_lookup(&s.sidecar, "field_025")));
    });
}
#[flux::bench(group = "sidecar_lookup_50")]
fn sequential_baseline_50(b: &mut Bencher) {
    DOC_50.with(|c| {
        let s = c.borrow();
        b.iter(|| black_box(extract_field(&s.raw, 0, "field_025")));
    });
}

#[flux::bench(group = "sidecar_lookup_200", severity = "critical")]
fn sidecar_get_200(b: &mut Bencher) {
    DOC_200.with(|c| {
        let s = c.borrow();
        b.iter(|| black_box(sidecar_lookup(&s.sidecar, "field_100")));
    });
}
#[flux::bench(group = "sidecar_lookup_200")]
fn sequential_baseline_200(b: &mut Bencher) {
    DOC_200.with(|c| {
        let s = c.borrow();
        b.iter(|| black_box(extract_field(&s.raw, 0, "field_100")));
    });
}

fn main() {
    if let Err(e) = fluxbench::run() {
        eprintln!("Error: {e}");
        std::process::exit(1);
    }
}
