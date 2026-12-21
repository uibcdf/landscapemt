//! Deterministic pseudo-random number generation for reproducible trajectories.
//!
//! Uses `SplitMix64` to expand `(master_seed, stream_id)` into independent
//! `Xoshiro256++` states, paired with the Marsaglia polar method for exact
//! standard normal draws. Zero external crate dependencies guarantees
//! bit-for-bit reproducibility across platforms and Rust toolchain updates.

#[derive(Clone, Debug)]
pub struct Rng {
    state: [u64; 4],
    spare_normal: Option<f64>,
}

fn splitmix64(x: &mut u64) -> u64 {
    *x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *x;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

impl Rng {
    /// Construct an independent deterministic stream for a trajectory index.
    pub fn from_seed_and_stream(master_seed: u64, stream_id: u64) -> Self {
        // Mix master seed and stream id cleanly through SplitMix64.
        let mut sm = master_seed ^ stream_id.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let mut state = [
            splitmix64(&mut sm),
            splitmix64(&mut sm),
            splitmix64(&mut sm),
            splitmix64(&mut sm),
        ];
        if state == [0, 0, 0, 0] {
            state[0] = 1;
        }
        Self {
            state,
            spare_normal: None,
        }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let result = self.state[0]
            .wrapping_add(self.state[3])
            .rotate_left(23)
            .wrapping_add(self.state[0]);

        let t = self.state[1] << 17;
        self.state[2] ^= self.state[0];
        self.state[3] ^= self.state[1];
        self.state[1] ^= self.state[2];
        self.state[0] ^= self.state[3];
        self.state[2] ^= t;
        self.state[3] = self.state[3].rotate_left(45);

        result
    }

    /// Uniform sample strictly inside `(0.0, 1.0)`.
    #[inline]
    pub fn uniform_open01(&mut self) -> f64 {
        const SCALE: f64 = 1.0 / ((1u64 << 53) as f64);
        ((self.next_u64() >> 11) as f64 + 0.5) * SCALE
    }

    /// Standard normal sample `N(0, 1)` via the Marsaglia polar method.
    #[inline]
    pub fn normal(&mut self) -> f64 {
        if let Some(spare) = self.spare_normal.take() {
            return spare;
        }
        loop {
            let u = 2.0 * self.uniform_open01() - 1.0;
            let v = 2.0 * self.uniform_open01() - 1.0;
            let s = u * u + v * v;
            if s > 0.0 && s < 1.0 {
                let scale = (-2.0 * s.ln() / s).sqrt();
                self.spare_normal = Some(v * scale);
                return u * scale;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normal_moments_are_accurate() {
        let mut rng = Rng::from_seed_and_stream(42, 0);
        let n = 200_000;
        let mut sum = 0.0;
        let mut sum_sq = 0.0;
        for _ in 0..n {
            let z = rng.normal();
            sum += z;
            sum_sq += z * z;
        }
        let mean = sum / (n as f64);
        let var = sum_sq / (n as f64) - mean * mean;
        assert!(mean.abs() < 0.01, "mean={mean}");
        assert!((var - 1.0).abs() < 0.015, "var={var}");
    }

    #[test]
    fn distinct_streams_diverge() {
        let mut r0 = Rng::from_seed_and_stream(7, 0);
        let mut r1 = Rng::from_seed_and_stream(7, 1);
        assert_ne!(r0.next_u64(), r1.next_u64());
    }
}
