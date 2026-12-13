//! Shape evaluation benchmarks.
//!
//! Migrated from `nodedb-lite/tests/shape_perf.rs` where the same workload
//! was a `#[test]` asserting a wall-clock budget. Wall-clock asserts in
//! tests are flaky and don't belong in the test suite — they belong here
//! where fluxbench runs them with bootstrap CIs and budgets via
//! `#[bench(budget = ...)]`.
//!
//! Workloads:
//!   * `shape_eval_1000_shapes_per_mutation` — evaluate one mutation
//!     against 1000 active shapes (matches `ShapeRegistry::evaluate_mutation`).
//!   * `shape_could_match_document` — fast path for document shapes.

use std::cell::RefCell;
use std::hint::black_box;

use fluxbench::flux;
use fluxbench::prelude::*;
use nodedb_types::sync::shape::{ShapeDefinition, ShapeType};

// ── Persistent state ────────────────────────────────────────────────────────

struct Shapes1k {
    shapes: Vec<ShapeDefinition>,
    i: usize,
}

impl Shapes1k {
    fn new() -> Self {
        let shapes: Vec<ShapeDefinition> = (0..1000)
            .map(|i: usize| {
                let shape_type = match i % 3 {
                    0 => ShapeType::Document {
                        collection: format!("collection_{}", i % 50),
                        predicate: Vec::new(),
                    },
                    1 => ShapeType::Vector {
                        collection: format!("collection_{}", i % 50),
                        field_name: None,
                    },
                    _ => ShapeType::Graph {
                        root_nodes: vec![format!("node_{i}")],
                        max_depth: 2,
                        edge_label: Some("RELATES_TO".into()),
                    },
                };
                ShapeDefinition {
                    shape_id: format!("shape-{i}"),
                    tenant_id: 1,
                    shape_type,
                    description: format!("shape {i}"),
                    field_filter: vec![],
                }
            })
            .collect();
        Self { shapes, i: 0 }
    }
}

struct DocShape {
    shape: ShapeDefinition,
}

impl DocShape {
    fn new() -> Self {
        Self {
            shape: ShapeDefinition {
                shape_id: "s1".into(),
                tenant_id: 1,
                shape_type: ShapeType::Document {
                    collection: "orders".into(),
                    predicate: Vec::new(),
                },
                description: "all orders".into(),
                field_filter: vec![],
            },
        }
    }
}

thread_local! {
    static SHAPES_1K: RefCell<Shapes1k> = RefCell::new(Shapes1k::new());
    static DOC_SHAPE: RefCell<DocShape> = RefCell::new(DocShape::new());
}

// ── Benchmarks ──────────────────────────────────────────────────────────────

/// Evaluate one mutation against 1000 active shapes — equivalent to
/// `ShapeRegistry::evaluate_mutation` for a single doc write.
#[flux::bench(group = "shape_eval", severity = "warning", budget = "1ms")]
fn shape_eval_1000_shapes_per_mutation(b: &mut Bencher) {
    SHAPES_1K.with(|cell| {
        let mut s = cell.borrow_mut();
        b.iter(|| {
            let i = s.i;
            let coll = format!("collection_{}", i % 50);
            let matches: Vec<String> = s
                .shapes
                .iter()
                .filter(|sh| sh.could_match(&coll, "doc-1"))
                .map(|sh| sh.shape_id.clone())
                .collect();
            s.i = i.wrapping_add(1);
            black_box(matches)
        });
    });
}

/// Fast path for the document-shape `could_match` check.
#[flux::bench(group = "shape_eval", severity = "info")]
fn shape_could_match_document(b: &mut Bencher) {
    DOC_SHAPE.with(|cell| {
        let s = cell.borrow();
        b.iter(|| {
            let hit = s.shape.could_match("orders", "o1");
            let miss = s.shape.could_match("users", "u1");
            black_box((hit, miss))
        });
    });
}

fn main() {
    if let Err(e) = fluxbench::run() {
        eprintln!("Error: {e}");
        std::process::exit(1);
    }
}
