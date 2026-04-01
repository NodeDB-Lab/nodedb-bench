//! Scrambled Zipfian distribution generator.
//!
//! Port of the YCSB Zipfian generator. Produces skewed access patterns
//! where a small number of "hot" items receive most of the accesses,
//! following Zipf's law with a configurable skew parameter.
//!
//! The scrambled variant hashes the output so that hot items are spread
//! across the keyspace rather than clustered at the beginning.

use rand::Rng;

/// Zipfian distribution generator with scrambled output.
///
/// Generates values in `[0, item_count)` with Zipfian skew, then
/// scrambles via FNV hash to spread hot keys across the keyspace.
pub struct ScrambledZipfian {
    item_count: u64,
    base: u64,
    zeta_n: f64,
    theta: f64,
    alpha: f64,
    eta: f64,
}

impl ScrambledZipfian {
    /// Create a new scrambled Zipfian generator.
    ///
    /// - `item_count`: number of items in the keyspace
    /// - `skew`: Zipfian constant (0.99 = YCSB default, higher = more skew)
    pub fn new(item_count: u64, skew: f64) -> Self {
        let theta = skew;
        let zeta_2 = zeta(2, theta);
        let zeta_n = zeta(item_count, theta);
        let alpha = 1.0 / (1.0 - theta);
        let eta = (1.0 - (2.0 / item_count as f64).powf(1.0 - theta)) / (1.0 - zeta_2 / zeta_n);

        Self {
            item_count,
            base: 0,
            zeta_n,
            theta,
            alpha,
            eta,
        }
    }

    /// Sample the next value in `[0, item_count)`.
    pub fn next(&self, rng: &mut impl Rng) -> u64 {
        let u: f64 = rng.random();
        let uz = u * self.zeta_n;

        let raw = if uz < 1.0 {
            self.base
        } else if uz < 1.0 + 0.5_f64.powf(self.theta) {
            self.base + 1
        } else {
            let spread = self.item_count as f64 * (self.eta * u - self.eta + 1.0).powf(self.alpha);
            self.base + spread as u64
        };

        // Scramble via FNV-1a to spread hot keys across keyspace.
        fnv_hash(raw) % self.item_count
    }
}

/// Compute the generalized harmonic number H_{n,theta}.
fn zeta(n: u64, theta: f64) -> f64 {
    let mut sum = 0.0;
    for i in 0..n {
        sum += 1.0 / ((i + 1) as f64).powf(theta);
    }
    sum
}

/// FNV-1a 64-bit hash of a u64 value.
fn fnv_hash(val: u64) -> u64 {
    const FNV_OFFSET: u64 = 0xcbf29ce484222325;
    const FNV_PRIME: u64 = 0x100000001b3;

    let bytes = val.to_le_bytes();
    let mut hash = FNV_OFFSET;
    for &b in &bytes {
        hash ^= b as u64;
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    hash
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn distribution_is_skewed() {
        let zipf = ScrambledZipfian::new(10_000, 0.99);
        let mut rng = rand::rng();
        let mut counts = vec![0u32; 10_000];

        for _ in 0..100_000 {
            let idx = zipf.next(&mut rng) as usize;
            counts[idx] += 1;
        }

        // Sort descending to check skew: top 1% of keys should get
        // significantly more hits than uniform (uniform = 10 each).
        counts.sort_unstable_by(|a, b| b.cmp(a));
        let top_100: u32 = counts[..100].iter().sum();
        let bottom_100: u32 = counts[9900..].iter().sum();

        // Top 1% should get at least 5x more than bottom 1%.
        assert!(
            top_100 > bottom_100 * 5,
            "top_100={top_100}, bottom_100={bottom_100}: not skewed enough"
        );
    }

    #[test]
    fn values_in_range() {
        let zipf = ScrambledZipfian::new(1_000, 0.99);
        let mut rng = rand::rng();
        for _ in 0..10_000 {
            let v = zipf.next(&mut rng);
            assert!(v < 1_000, "value {v} out of range");
        }
    }
}
