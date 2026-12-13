//! Data generators for benchmark datasets.
//!
//! Produces KV records and JSON documents at configurable sizes
//! for consistent benchmarking across all engines.

/// Generate a KV key from an integer index.
///
/// Keys are zero-padded strings for consistent byte length and
/// natural sort order (important for scan benchmarks).
pub fn kv_key(index: u64) -> Vec<u8> {
    format!("key:{index:010}").into_bytes()
}

/// Generate a KV value of the specified size in bytes.
///
/// Fills with a deterministic pattern based on the index
/// so values are unique but reproducible.
pub fn kv_value(index: u64, size: usize) -> Vec<u8> {
    let mut buf = vec![0u8; size];
    let seed = index.to_le_bytes();
    for (i, byte) in buf.iter_mut().enumerate() {
        *byte = seed[i % 8] ^ (i as u8);
    }
    buf
}

/// Generate a product catalog JSON document.
///
/// ~2KB per document with indexed fields (category, price).
pub fn catalog_document(index: u64) -> serde_json::Value {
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
    let category = CATEGORIES[(index as usize) % CATEGORIES.len()];
    let price = 9.99 + (index % 500) as f64 * 0.5;

    serde_json::json!({
        "name": format!("Product {index}"),
        "category": category,
        "price": price,
        "in_stock": !index.is_multiple_of(7),
        "sku": format!("SKU-{index:08}"),
        "tags": [
            format!("tag-{}", index % 20),
            format!("tag-{}", index % 13),
        ],
        "description": "x".repeat(1500),
    })
}

/// One sparse genotype call from a VCF-shape dataset.
///
/// The 1000 Genomes / TileDB-VCF schema is a 2-D sparse array
/// `(variant_id, sample_id) -> genotype: i8` where the genotype encoding is:
///   * `0` → homozygous reference
///   * `1` → heterozygous
///   * `2` → homozygous alternate
///   * `-1` → missing call (not present in the source VCF)
///
/// Real-world VCFs are sparse: rare SNPs have ~95 % missing samples, common
/// SNPs ~30 %. The synthetic generator below uses a 50 % presence rate
/// (`presence_per_million = 500_000`) to sit between those poles.
pub struct VcfGenotypeCall {
    pub variant_id: u32,
    pub sample_id: u16,
    /// Genotype code: `0`, `1`, `2`. Missing-call cells are simply absent
    /// from the returned vector (they would appear as gaps in a dense
    /// representation).
    pub genotype: i8,
}

/// Deterministically generate a sparse VCF-shape dataset.
///
/// `n_variants` × `n_samples` is the dense grid; the returned vector contains
/// only the cells that pass the per-cell presence filter
/// (`presence_per_million / 1_000_000` of the dense grid). The presence
/// pattern derives from a splitmix hash of the `(variant_id, sample_id)`
/// pair so a benchmark and its baseline see identical inputs without
/// sharing state.
pub fn vcf_calls(
    n_variants: u32,
    n_samples: u16,
    presence_per_million: u32,
) -> Vec<VcfGenotypeCall> {
    debug_assert!(presence_per_million <= 1_000_000);
    let mut calls = Vec::with_capacity(
        (n_variants as usize)
            .saturating_mul(n_samples as usize)
            .saturating_mul(presence_per_million as usize)
            / 1_000_000,
    );
    for v in 0..n_variants {
        for s in 0..n_samples {
            let mut h = (v as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            h ^= (s as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            h ^= h >> 30;
            h = h.wrapping_mul(0x94D0_49BB_1331_11EB);
            h ^= h >> 27;
            let bucket = (h as u32) % 1_000_000;
            if bucket >= presence_per_million {
                continue;
            }
            // 70 % hom-ref, 25 % het, 5 % hom-alt — typical common-SNP mix.
            let genotype = match (h >> 32) as u32 % 100 {
                0..=69 => 0i8,
                70..=94 => 1,
                _ => 2,
            };
            calls.push(VcfGenotypeCall {
                variant_id: v,
                sample_id: s,
                genotype,
            });
        }
    }
    calls
}

/// Generate a timeseries/metrics record as JSON.
///
/// ~200 bytes per record, simulating a DevOps metrics payload.
pub fn metrics_record(index: u64) -> serde_json::Value {
    let host_id = index % 100;
    serde_json::json!({
        "ts": 1700000000 + index,
        "host": format!("host-{host_id:03}"),
        "cpu": 10.0 + (index % 90) as f64,
        "mem": 20.0 + (index % 80) as f64,
        "disk": 30.0 + (index % 70) as f64,
        "net_in": index % 10_000,
        "net_out": index % 8_000,
        "status": if index.is_multiple_of(50) { "warn" } else { "ok" },
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kv_key_sorted() {
        let a = kv_key(0);
        let b = kv_key(1);
        let c = kv_key(99999);
        assert!(a < b);
        assert!(b < c);
    }

    #[test]
    fn kv_value_correct_size() {
        assert_eq!(kv_value(42, 1024).len(), 1024);
        assert_eq!(kv_value(0, 64).len(), 64);
    }

    #[test]
    fn catalog_doc_has_fields() {
        let doc = catalog_document(42);
        assert!(doc["name"].is_string());
        assert!(doc["category"].is_string());
        assert!(doc["price"].is_number());
        assert!(doc["description"].is_string());
    }
}
