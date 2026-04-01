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
        "in_stock": index % 7 != 0,
        "sku": format!("SKU-{index:08}"),
        "tags": [
            format!("tag-{}", index % 20),
            format!("tag-{}", index % 13),
        ],
        "description": "x".repeat(1500),
    })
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
        "status": if index % 50 == 0 { "warn" } else { "ok" },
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
