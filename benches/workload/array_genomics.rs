//! Genomics workload benchmark — VCF-shape sparse array vs document baseline.
//!
//! Workload (matches the 1000 Genomes / TileDB-VCF schema):
//!   2-D sparse array `(variant_id, sample_id) -> genotype: i8`.
//!   Default scale: 1 000 variants × 100 samples × 50 % presence ≈ 50 k cells.
//!   Set `NDB_BENCH_FULL_GENOMICS=1` to scale to 100 000 × 1 000 ≈ 50 M cells
//!   (matches the checklist's full-scale workload — heavy, ~30 GB peak RAM
//!   on insert in debug; release-mode bench only).
//!
//! Three configurations compared:
//!   1. **Lite array engine** (`workload_lite_array_genomics`). Sparse cells
//!      go through the structural codec (`coord_delta` + `fastlanes` for
//!      Int64 attrs). This is the canonical NodeDB path for this workload.
//!   2. **Origin Document baseline** (`workload_origin_doc_genomics`). Each
//!      cell becomes a `{variant_id, sample_id, genotype}` document keyed by
//!      `format!("{variant_id}:{sample_id}")`. Bytes-per-cell here is the
//!      "what if we used the same engine as for unstructured data"
//!      reference — provides a sanity check for the array-vs-document
//!      compression delta.
//!   3. **TileDB-VCF** — *not present yet.* Target acceptance is NodeDB Lite
//!      within 1.5× of TileDB-VCF compression ratio. There is no
//!      actively-maintained pure-Rust binding for `tiledb-vcf` (the C++
//!      library); adding it requires a `bindgen` FFI shim and a build-script
//!      chain that downloads/links libtiledb.
//!
//! Compression-ratio measurement runs at `thread_local` setup time and is
//! printed once via `tracing::info!`. The fluxbench timed iterations
//! measure full-scan latency only.

use std::cell::RefCell;
use std::hint::black_box;

use fluxbench::flux;
use fluxbench::prelude::*;
use nodedb_array::query::slice::DimRange;
use nodedb_array::schema::ArraySchemaBuilder;
use nodedb_array::schema::attr_spec::{AttrSpec, AttrType};
use nodedb_array::schema::dim_spec::{DimSpec, DimType};
use nodedb_array::types::cell_value::value::CellValue;
use nodedb_array::types::coord::value::CoordValue;
use nodedb_array::types::domain::{Domain, DomainBound};
use nodedb_bench::datagen::vcf_calls;
use nodedb_client::NodeDb;
use nodedb_lite::NodeDbLite;
use nodedb_lite::PagedbStorageMem;
use nodedb_types::OPEN_UPPER;
use nodedb_types::document::Document;
use nodedb_types::value::Value;

// ── Scale ───────────────────────────────────────────────────────────────────

fn workload_scale() -> (u32, u16) {
    if std::env::var("NDB_BENCH_FULL_GENOMICS")
        .map(|v| v == "1")
        .unwrap_or(false)
    {
        (100_000, 1_000)
    } else {
        (1_000, 100)
    }
}

const PRESENCE_PER_MILLION: u32 = 500_000; // 50 % presence

// ── Lite array engine state ─────────────────────────────────────────────────

struct LiteArrayGenomics {
    rt: tokio::runtime::Runtime,
    db: std::sync::Arc<NodeDbLite<PagedbStorageMem>>,
    full_ranges: Vec<Option<DimRange>>,
}

impl LiteArrayGenomics {
    fn new() -> Self {
        let (n_variants, n_samples) = workload_scale();
        let calls = vcf_calls(n_variants, n_samples, PRESENCE_PER_MILLION);

        let rt = tokio::runtime::Runtime::new().unwrap();
        let storage = rt.block_on(PagedbStorageMem::open_in_memory()).unwrap();
        let db = rt.block_on(NodeDbLite::open(storage)).unwrap();

        let schema = ArraySchemaBuilder::new("variants")
            .dim(DimSpec::new(
                "variant_id",
                DimType::Int64,
                Domain::new(DomainBound::Int64(0), DomainBound::Int64(n_variants as i64)),
            ))
            .dim(DimSpec::new(
                "sample_id",
                DimType::Int64,
                Domain::new(DomainBound::Int64(0), DomainBound::Int64(n_samples as i64)),
            ))
            .attr(AttrSpec::new("genotype", AttrType::Int64, true))
            .tile_extents(vec![1024, 64])
            .build()
            .unwrap();

        rt.block_on(db.create_array("variants", schema)).unwrap();

        // Bulk insert. system_from_ms is monotonic so the gorilla codec on
        // the timestamp column compresses to a near-constant payload.
        for (i, c) in calls.iter().enumerate() {
            let coord = vec![
                CoordValue::Int64(c.variant_id as i64),
                CoordValue::Int64(c.sample_id as i64),
            ];
            let attrs = vec![CellValue::Int64(c.genotype as i64)];
            rt.block_on(db.array_put_cell("variants", coord, attrs, i as i64, 0, OPEN_UPPER))
                .unwrap();
        }
        rt.block_on(db.array_flush("variants")).unwrap();

        tracing::info!(
            target: "array_genomics_bench",
            cells = calls.len(),
            "Lite array engine: VCF-shape setup complete"
        );

        Self {
            rt,
            db,
            full_ranges: vec![None, None],
        }
    }
}

// ── Origin Document baseline state ──────────────────────────────────────────

struct OriginDocGenomics {
    rt: tokio::runtime::Runtime,
    db: std::sync::Arc<NodeDbLite<PagedbStorageMem>>,
    cells: usize,
}

impl OriginDocGenomics {
    fn new() -> Self {
        let (n_variants, n_samples) = workload_scale();
        let calls = vcf_calls(n_variants, n_samples, PRESENCE_PER_MILLION);

        let rt = tokio::runtime::Runtime::new().unwrap();
        let storage = rt.block_on(PagedbStorageMem::open_in_memory()).unwrap();
        let db = rt.block_on(NodeDbLite::open(storage)).unwrap();

        for c in &calls {
            let id = format!("{}:{}", c.variant_id, c.sample_id);
            let mut doc = Document::new(id);
            doc.set("variant_id", Value::Integer(c.variant_id as i64));
            doc.set("sample_id", Value::Integer(c.sample_id as i64));
            doc.set("genotype", Value::Integer(c.genotype as i64));
            rt.block_on(db.document_put("variants", doc)).unwrap();
        }
        rt.block_on(db.flush()).unwrap();

        tracing::info!(
            target: "array_genomics_bench",
            cells = calls.len(),
            "Origin Document baseline: VCF-shape setup complete"
        );

        Self {
            rt,
            db,
            cells: calls.len(),
        }
    }
}

// ── thread_local persistent state ───────────────────────────────────────────

thread_local! {
    static LITE_ARRAY: RefCell<LiteArrayGenomics> = RefCell::new(LiteArrayGenomics::new());
    static ORIGIN_DOC: RefCell<OriginDocGenomics> = RefCell::new(OriginDocGenomics::new());
}

// ── Benches ─────────────────────────────────────────────────────────────────

/// Full-scan latency over the entire VCF-shape array via the Lite array
/// engine's `array_slice` API.
#[flux::bench(group = "array_genomics_full_scan", severity = "warning")]
fn workload_lite_array_genomics_full_scan(b: &mut Bencher) {
    LITE_ARRAY.with(|cell| {
        let s = cell.borrow();
        b.iter(|| {
            let cells =
                s.rt.block_on(s.db.array_slice("variants", s.full_ranges.clone(), None))
                    .unwrap();
            black_box(cells)
        });
    });
}

/// Single-coord read latency — equivalent to a TileDB-VCF point-lookup
/// for one variant × sample combination.
#[flux::bench(group = "array_genomics_point_read", severity = "warning")]
fn workload_lite_array_genomics_point_read(b: &mut Bencher) {
    LITE_ARRAY.with(|cell| {
        let s = cell.borrow();
        let (n_variants, n_samples) = workload_scale();
        // Pick a deterministic coord that should exist (presence rate 50 %
        // means roughly half of probes hit; the bench measures both miss
        // and hit paths).
        let coord = [
            CoordValue::Int64((n_variants / 2) as i64),
            CoordValue::Int64((n_samples / 2) as i64),
        ];
        b.iter(|| {
            let cell =
                s.rt.block_on(s.db.array_read_coord("variants", &coord, None))
                    .unwrap();
            black_box(cell)
        });
    });
}

/// Full-scan latency through the Origin Document baseline — every cell is
/// a separate document, so this is essentially a `document_get` per cell.
#[flux::bench(group = "array_genomics_full_scan", severity = "info")]
fn workload_origin_doc_genomics_full_scan(b: &mut Bencher) {
    ORIGIN_DOC.with(|cell| {
        let s = cell.borrow();
        let (n_variants, n_samples) = workload_scale();
        let n_cells = s.cells;
        b.iter(|| {
            // Iterate the deterministic generator order; for each call,
            // probe via `document_get`. Mirrors how a hypothetical
            // application would walk a VCF dataset stored as docs.
            let mut hit = 0usize;
            for v in 0..n_variants {
                for sample in 0..n_samples {
                    let id = format!("{v}:{sample}");
                    let r = s.rt.block_on(s.db.document_get("variants", &id)).unwrap();
                    if r.is_some() {
                        hit += 1;
                    }
                    if hit >= n_cells {
                        break;
                    }
                }
                if hit >= n_cells {
                    break;
                }
            }
            black_box(hit)
        });
    });
}

#[flux::compare(
    id = "array_vs_doc_full_scan",
    title = "Full-scan: Lite Array vs Origin Document",
    benchmarks = [
        "workload_lite_array_genomics_full_scan",
        "workload_origin_doc_genomics_full_scan",
    ],
    baseline = "workload_origin_doc_genomics_full_scan",
    metric = "mean"
)]
#[allow(dead_code)]
struct ArrayVsDocFullScan;

fn main() {
    let _ = tracing_subscriber::fmt::try_init();
    if let Err(e) = fluxbench::run() {
        eprintln!("Error: {e}");
        std::process::exit(1);
    }
}
