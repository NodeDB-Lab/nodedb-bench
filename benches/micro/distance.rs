// SPDX-License-Identifier: Apache-2.0

//! Dtype-aware distance kernel benchmarks (D3-D8).
//!
//! Matrix: dtype × metric × dimension × SIMD tier (detected at runtime).
//!
//! Three dimension groups: 256 (small embedding), 768 (BERT-base /
//! sentence-transformers), 1536 (OpenAI text-embedding-3-small).
//! Three metrics: L2, Cosine, InnerProduct.
//! Three dtypes: F32, F16, BF16.
//!
//! That's 27 bench functions total. Each times only `distance_typed` — setup
//! (buffer encoding) is done once per thread outside the timed loop.
//!
//! The active SIMD tier is printed to stderr at startup so it appears in bench
//! output and makes SIMD-tier comparisons possible across host builds.

use std::cell::RefCell;
use std::hint::black_box;

use fluxbench::flux;
use fluxbench::prelude::*;
use nodedb_types::vector_distance::DistanceMetric;
use nodedb_types::vector_dtype::VectorStorageDtype;
use nodedb_vector::distance::dispatch::distance_typed;
use nodedb_vector::dtype::cast_from_f32;

// ── Deterministic vector generator ──────────────────────────────────────────
//
// Produces two distinct, finite, non-zero vectors. No `rand` dependency.
// Pattern A: i*31+7 mod 1000, scaled by 1/100.
// Pattern B: i*17+3 mod 1000, scaled by 1/100.
// The two patterns differ at every dimension so cosine distance is never 0.

fn make_pair(dim: usize, dtype: VectorStorageDtype) -> (Vec<u8>, Vec<u8>) {
    let a: Vec<f32> = (0..dim)
        .map(|i| ((i * 31 + 7) % 1000) as f32 / 100.0)
        .collect();
    let b: Vec<f32> = (0..dim)
        .map(|i| ((i * 17 + 3) % 1000) as f32 / 100.0)
        .collect();
    (cast_from_f32(&a, dtype), cast_from_f32(&b, dtype))
}

// ── Per-(dim, dtype) thread-local byte-buffer pairs ─────────────────────────
//
// Nine thread-locals covering all (dim, dtype) combos. Each is initialised
// on first use and kept alive for the lifetime of the bench thread.

thread_local! {
    static D256_F32:  RefCell<Option<(Vec<u8>, Vec<u8>)>> = const { RefCell::new(None) };
    static D256_F16:  RefCell<Option<(Vec<u8>, Vec<u8>)>> = const { RefCell::new(None) };
    static D256_BF16: RefCell<Option<(Vec<u8>, Vec<u8>)>> = const { RefCell::new(None) };

    static D768_F32:  RefCell<Option<(Vec<u8>, Vec<u8>)>> = const { RefCell::new(None) };
    static D768_F16:  RefCell<Option<(Vec<u8>, Vec<u8>)>> = const { RefCell::new(None) };
    static D768_BF16: RefCell<Option<(Vec<u8>, Vec<u8>)>> = const { RefCell::new(None) };

    static D1536_F32:  RefCell<Option<(Vec<u8>, Vec<u8>)>> = const { RefCell::new(None) };
    static D1536_F16:  RefCell<Option<(Vec<u8>, Vec<u8>)>> = const { RefCell::new(None) };
    static D1536_BF16: RefCell<Option<(Vec<u8>, Vec<u8>)>> = const { RefCell::new(None) };
}

// ── Bench helpers ────────────────────────────────────────────────────────────

macro_rules! bench_dist {
    ($tls:ident, $metric:expr, $dtype:expr, $dim:expr, $b:ident) => {
        $tls.with(|cell| {
            let mut guard = cell.borrow_mut();
            if guard.is_none() {
                *guard = Some(make_pair($dim, $dtype));
            }
            let (q, c) = guard.as_ref().unwrap();
            // Clone slices so borrow does not escape the closure.
            let q: &[u8] = q.as_slice();
            let c: &[u8] = c.as_slice();
            // SAFETY: borrows end before guard is dropped.
            let q_ptr = q.as_ptr();
            let c_ptr = c.as_ptr();
            let q_len = q.len();
            let c_len = c.len();
            drop(guard);
            // Reconstruct slices. The backing Vec<u8> lives in the thread-local
            // for the duration of the benchmark thread, so the raw pointers are valid.
            let q_slice = unsafe { std::slice::from_raw_parts(q_ptr, q_len) };
            let c_slice = unsafe { std::slice::from_raw_parts(c_ptr, c_len) };
            $b.iter(|| {
                black_box(
                    distance_typed(
                        $metric,
                        $dtype,
                        black_box(q_slice),
                        black_box(c_slice),
                        $dim,
                    )
                    .unwrap(),
                )
            });
        });
    };
}

// ── dim=256 group ────────────────────────────────────────────────────────────

#[flux::bench(group = "distance_d256", severity = "warning")]
fn dist_l2_f32_d256(b: &mut Bencher) {
    bench_dist!(
        D256_F32,
        DistanceMetric::L2,
        VectorStorageDtype::F32,
        256,
        b
    );
}

#[flux::bench(group = "distance_d256", severity = "warning")]
fn dist_l2_f16_d256(b: &mut Bencher) {
    bench_dist!(
        D256_F16,
        DistanceMetric::L2,
        VectorStorageDtype::F16,
        256,
        b
    );
}

#[flux::bench(group = "distance_d256", severity = "warning")]
fn dist_l2_bf16_d256(b: &mut Bencher) {
    bench_dist!(
        D256_BF16,
        DistanceMetric::L2,
        VectorStorageDtype::BF16,
        256,
        b
    );
}

#[flux::bench(group = "distance_d256", severity = "warning")]
fn dist_cos_f32_d256(b: &mut Bencher) {
    bench_dist!(
        D256_F32,
        DistanceMetric::Cosine,
        VectorStorageDtype::F32,
        256,
        b
    );
}

#[flux::bench(group = "distance_d256", severity = "warning")]
fn dist_cos_f16_d256(b: &mut Bencher) {
    bench_dist!(
        D256_F16,
        DistanceMetric::Cosine,
        VectorStorageDtype::F16,
        256,
        b
    );
}

#[flux::bench(group = "distance_d256", severity = "warning")]
fn dist_cos_bf16_d256(b: &mut Bencher) {
    bench_dist!(
        D256_BF16,
        DistanceMetric::Cosine,
        VectorStorageDtype::BF16,
        256,
        b
    );
}

#[flux::bench(group = "distance_d256", severity = "warning")]
fn dist_ip_f32_d256(b: &mut Bencher) {
    bench_dist!(
        D256_F32,
        DistanceMetric::InnerProduct,
        VectorStorageDtype::F32,
        256,
        b
    );
}

#[flux::bench(group = "distance_d256", severity = "warning")]
fn dist_ip_f16_d256(b: &mut Bencher) {
    bench_dist!(
        D256_F16,
        DistanceMetric::InnerProduct,
        VectorStorageDtype::F16,
        256,
        b
    );
}

#[flux::bench(group = "distance_d256", severity = "warning")]
fn dist_ip_bf16_d256(b: &mut Bencher) {
    bench_dist!(
        D256_BF16,
        DistanceMetric::InnerProduct,
        VectorStorageDtype::BF16,
        256,
        b
    );
}

// ── dim=768 group ────────────────────────────────────────────────────────────

#[flux::bench(group = "distance_d768", severity = "warning")]
fn dist_l2_f32_d768(b: &mut Bencher) {
    bench_dist!(
        D768_F32,
        DistanceMetric::L2,
        VectorStorageDtype::F32,
        768,
        b
    );
}

#[flux::bench(group = "distance_d768", severity = "warning")]
fn dist_l2_f16_d768(b: &mut Bencher) {
    bench_dist!(
        D768_F16,
        DistanceMetric::L2,
        VectorStorageDtype::F16,
        768,
        b
    );
}

#[flux::bench(group = "distance_d768", severity = "warning")]
fn dist_l2_bf16_d768(b: &mut Bencher) {
    bench_dist!(
        D768_BF16,
        DistanceMetric::L2,
        VectorStorageDtype::BF16,
        768,
        b
    );
}

#[flux::bench(group = "distance_d768", severity = "warning")]
fn dist_cos_f32_d768(b: &mut Bencher) {
    bench_dist!(
        D768_F32,
        DistanceMetric::Cosine,
        VectorStorageDtype::F32,
        768,
        b
    );
}

#[flux::bench(group = "distance_d768", severity = "warning")]
fn dist_cos_f16_d768(b: &mut Bencher) {
    bench_dist!(
        D768_F16,
        DistanceMetric::Cosine,
        VectorStorageDtype::F16,
        768,
        b
    );
}

#[flux::bench(group = "distance_d768", severity = "warning")]
fn dist_cos_bf16_d768(b: &mut Bencher) {
    bench_dist!(
        D768_BF16,
        DistanceMetric::Cosine,
        VectorStorageDtype::BF16,
        768,
        b
    );
}

#[flux::bench(group = "distance_d768", severity = "warning")]
fn dist_ip_f32_d768(b: &mut Bencher) {
    bench_dist!(
        D768_F32,
        DistanceMetric::InnerProduct,
        VectorStorageDtype::F32,
        768,
        b
    );
}

#[flux::bench(group = "distance_d768", severity = "warning")]
fn dist_ip_f16_d768(b: &mut Bencher) {
    bench_dist!(
        D768_F16,
        DistanceMetric::InnerProduct,
        VectorStorageDtype::F16,
        768,
        b
    );
}

#[flux::bench(group = "distance_d768", severity = "warning")]
fn dist_ip_bf16_d768(b: &mut Bencher) {
    bench_dist!(
        D768_BF16,
        DistanceMetric::InnerProduct,
        VectorStorageDtype::BF16,
        768,
        b
    );
}

// ── dim=1536 group ───────────────────────────────────────────────────────────

#[flux::bench(group = "distance_d1536", severity = "warning")]
fn dist_l2_f32_d1536(b: &mut Bencher) {
    bench_dist!(
        D1536_F32,
        DistanceMetric::L2,
        VectorStorageDtype::F32,
        1536,
        b
    );
}

#[flux::bench(group = "distance_d1536", severity = "warning")]
fn dist_l2_f16_d1536(b: &mut Bencher) {
    bench_dist!(
        D1536_F16,
        DistanceMetric::L2,
        VectorStorageDtype::F16,
        1536,
        b
    );
}

#[flux::bench(group = "distance_d1536", severity = "warning")]
fn dist_l2_bf16_d1536(b: &mut Bencher) {
    bench_dist!(
        D1536_BF16,
        DistanceMetric::L2,
        VectorStorageDtype::BF16,
        1536,
        b
    );
}

#[flux::bench(group = "distance_d1536", severity = "warning")]
fn dist_cos_f32_d1536(b: &mut Bencher) {
    bench_dist!(
        D1536_F32,
        DistanceMetric::Cosine,
        VectorStorageDtype::F32,
        1536,
        b
    );
}

#[flux::bench(group = "distance_d1536", severity = "warning")]
fn dist_cos_f16_d1536(b: &mut Bencher) {
    bench_dist!(
        D1536_F16,
        DistanceMetric::Cosine,
        VectorStorageDtype::F16,
        1536,
        b
    );
}

#[flux::bench(group = "distance_d1536", severity = "warning")]
fn dist_cos_bf16_d1536(b: &mut Bencher) {
    bench_dist!(
        D1536_BF16,
        DistanceMetric::Cosine,
        VectorStorageDtype::BF16,
        1536,
        b
    );
}

#[flux::bench(group = "distance_d1536", severity = "warning")]
fn dist_ip_f32_d1536(b: &mut Bencher) {
    bench_dist!(
        D1536_F32,
        DistanceMetric::InnerProduct,
        VectorStorageDtype::F32,
        1536,
        b
    );
}

#[flux::bench(group = "distance_d1536", severity = "warning")]
fn dist_ip_f16_d1536(b: &mut Bencher) {
    bench_dist!(
        D1536_F16,
        DistanceMetric::InnerProduct,
        VectorStorageDtype::F16,
        1536,
        b
    );
}

#[flux::bench(group = "distance_d1536", severity = "warning")]
fn dist_ip_bf16_d1536(b: &mut Bencher) {
    bench_dist!(
        D1536_BF16,
        DistanceMetric::InnerProduct,
        VectorStorageDtype::BF16,
        1536,
        b
    );
}

// ── Entry point ───────────────────────────────────────────────────────────────

fn main() {
    let tier = nodedb_vector::distance::simd::runtime().name;
    eprintln!("[distance bench] SIMD tier: {tier}");
    if let Err(e) = fluxbench::run() {
        eprintln!("Error: {e}");
        std::process::exit(1);
    }
}
