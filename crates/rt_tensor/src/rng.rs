//! A small, fast, deterministic random number generator (xorshift64*), with uniform and normal floats.

pub struct Rng {
    state: u64,
    spare: Option<f32>,
}

impl Rng {
    pub fn new(seed: u64) -> Rng {
        // The state must never be zero.
        let mixed = seed ^ 0x9E37_79B9_7F4A_7C15;
        Rng { state: if mixed == 0 { 1 } else { mixed }, spare: None }
    }

    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    /// A float in [0, 1) with 24 random bits.
    pub fn uniform(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 * (1.0 / 16777216.0)
    }

    /// A float in [low, high).
    pub fn uniform_range(&mut self, low: f32, high: f32) -> f32 {
        low + (high - low) * self.uniform()
    }

    /// An integer in 0..n.
    pub fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }

    /// A standard normal value (Box-Muller).
    pub fn normal(&mut self) -> f32 {
        if let Some(value) = self.spare.take() {
            return value;
        }
        let mut u1 = self.uniform();
        if u1 < 1.0e-7 {
            u1 = 1.0e-7;
        }
        let u2 = self.uniform();
        let radius = (-2.0f32 * u1.ln()).sqrt();
        let angle = 2.0f32 * core::f32::consts::PI * u2;
        self.spare = Some(radius * angle.sin());
        radius * angle.cos()
    }

    pub fn fill_uniform(&mut self, out: &mut [f32], low: f32, high: f32) {
        for value in out.iter_mut() {
            *value = low + (high - low) * self.uniform();
        }
    }

    pub fn fill_normal(&mut self, out: &mut [f32], mean: f32, std: f32) {
        for value in out.iter_mut() {
            *value = mean + std * self.normal();
        }
    }

    /// Shuffles a slice in place (Fisher-Yates).
    pub fn shuffle<T>(&mut self, items: &mut [T]) {
        let n = items.len();
        if n < 2 {
            return;
        }
        for i in (1..n).rev() {
            let j = self.below(i + 1);
            items.swap(i, j);
        }
    }
}
