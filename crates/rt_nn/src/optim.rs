//! Adam with decoupled weight decay (AdamW).

use rt_tensor::Tensor;

use crate::graph::{Graph, Var};

pub struct Adam {
    pub lr: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub weight_decay: f32,
    pub steps: usize,
    params: Vec<Var>,
    m: Vec<Tensor>,
    v: Vec<Tensor>,
}

impl Adam {
    /// An optimizer over every parameter of the graph, with zero moments.
    pub fn new(g: &Graph, lr: f32, beta1: f32, beta2: f32, eps: f32, weight_decay: f32) -> Adam {
        let params = g.params();
        let mut m = Vec::with_capacity(params.len());
        let mut v = Vec::with_capacity(params.len());
        for &p in params.iter() {
            m.push(Tensor::zeros(g.shape(p), g.device));
            v.push(Tensor::zeros(g.shape(p), g.device));
        }
        Adam { lr, beta1, beta2, eps, weight_decay, steps: 0, params, m, v }
    }

    /// Updates every parameter that has a gradient, with the learning rate `lr`.
    pub fn step(&mut self, g: &mut Graph, lr: f32) {
        self.steps += 1;
        let t = self.steps as f32;
        let c1 = 1.0 / (1.0 - self.beta1.powf(t));
        let c2 = 1.0 / (1.0 - self.beta2.powf(t));
        for i in 0..self.params.len() {
            let param = self.params[i];
            // Biases and norm parameters (1-d) get no weight decay, as is usual.
            let wd = if g.shape(param).ndim() >= 2 { self.weight_decay } else { 0.0 };
            g.adam_update(param, &mut self.m[i], &mut self.v[i], lr, self.beta1, self.beta2, self.eps, wd, c1, c2);
        }
    }
}

/// A learning rate with linear warmup and cosine decay to `floor * peak`.
pub fn cosine_schedule(step: usize, total: usize, warmup: usize, peak: f32, floor: f32) -> f32 {
    if step < warmup {
        return peak * (step as f32 + 1.0) / warmup as f32;
    }
    let progress = if total > warmup { (step - warmup) as f32 / (total - warmup) as f32 } else { 1.0 };
    let progress = if progress > 1.0 { 1.0 } else { progress };
    let cosine = 0.5 * (1.0 + (core::f32::consts::PI * progress).cos());
    peak * (floor + (1.0 - floor) * cosine)
}
