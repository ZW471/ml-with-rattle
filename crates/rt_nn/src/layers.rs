//! Layers: plain structs of parameter handles with a `forward` over a `Graph`.

use rt_tensor::{BinOp, Indices, Rng, Shape, Tensor};

use crate::graph::{Graph, Var};

/// y = x W + b, with W of shape [in, out]. Inputs may have any leading dimensions.
pub struct Linear {
    pub w: Var,
    pub b: Option<Var>,
    pub in_dim: usize,
    pub out_dim: usize,
}

impl Linear {
    /// Uniform initialization in +-1/sqrt(in), as torch does.
    pub fn new(g: &mut Graph, in_dim: usize, out_dim: usize, bias: bool, rng: &mut Rng) -> Linear {
        let bound = 1.0 / (in_dim as f32).sqrt();
        let w = g.param(Tensor::rand_uniform(Shape::d2(in_dim, out_dim), -bound, bound, rng, g.device));
        let b = if bias { Some(g.param(Tensor::zeros(Shape::d1(out_dim), g.device))) } else { None };
        Linear { w, b, in_dim, out_dim }
    }

    /// Zero initialization, for layers that should start as the identity's contribution (adaLN-Zero).
    pub fn zeros(g: &mut Graph, in_dim: usize, out_dim: usize, bias: bool) -> Linear {
        let w = g.param(Tensor::zeros(Shape::d2(in_dim, out_dim), g.device));
        let b = if bias { Some(g.param(Tensor::zeros(Shape::d1(out_dim), g.device))) } else { None };
        Linear { w, b, in_dim, out_dim }
    }

    pub fn forward(&self, g: &mut Graph, x: Var) -> Var {
        let shape = g.shape(x);
        assert!(shape.cols() == self.in_dim, "Linear: input has {} features, expected {}", shape.cols(), self.in_dim);
        let rows = shape.rows();
        let flat = if shape.ndim() == 2 { x } else { g.reshape(x, Shape::d2(rows, self.in_dim)) };
        let mut y = g.matmul(flat, self.w, false, false);
        if let Some(b) = self.b {
            y = g.bcast_row(BinOp::Add, y, b);
        }
        if shape.ndim() == 2 {
            y
        } else {
            let mut dims = shape.to_vec();
            let last = dims.len() - 1;
            dims[last] = self.out_dim;
            g.reshape(y, Shape::new(&dims))
        }
    }
}

/// Normalizes the last dimension, with an optional learned scale and shift.
pub struct LayerNorm {
    pub gamma: Option<Var>,
    pub beta: Option<Var>,
    pub eps: f32,
}

impl LayerNorm {
    pub fn new(g: &mut Graph, dim: usize, affine: bool) -> LayerNorm {
        if affine {
            let gamma = g.param(Tensor::full(Shape::d1(dim), 1.0, g.device));
            let beta = g.param(Tensor::zeros(Shape::d1(dim), g.device));
            LayerNorm { gamma: Some(gamma), beta: Some(beta), eps: 1e-5 }
        } else {
            LayerNorm { gamma: None, beta: None, eps: 1e-5 }
        }
    }

    pub fn forward(&self, g: &mut Graph, x: Var) -> Var {
        let mut y = g.layernorm(x, self.eps);
        if let Some(gamma) = self.gamma {
            y = g.bcast_row(BinOp::Mul, y, gamma);
        }
        if let Some(beta) = self.beta {
            y = g.bcast_row(BinOp::Add, y, beta);
        }
        y
    }
}

/// A lookup table of vectors.
pub struct Embedding {
    pub table: Var,
    pub dim: usize,
}

impl Embedding {
    pub fn new(g: &mut Graph, count: usize, dim: usize, std: f32, rng: &mut Rng) -> Embedding {
        let table = g.param(Tensor::randn(Shape::d2(count, dim), std, rng, g.device));
        Embedding { table, dim }
    }

    /// The rows at `indices`, as [n, dim].
    pub fn forward(&self, g: &mut Graph, indices: &[i32]) -> Var {
        let idx = Indices::new(indices.to_vec(), g.device);
        g.gather(self.table, idx)
    }
}

/// Multi-head self-attention over [batch, tokens, dim].
pub struct Attention {
    pub q: Linear,
    pub k: Linear,
    pub v: Linear,
    pub o: Linear,
    pub heads: usize,
    pub dim: usize,
    /// Whether each token may only attend to itself and earlier tokens.
    pub causal: bool,
}

impl Attention {
    pub fn new(g: &mut Graph, dim: usize, heads: usize, rng: &mut Rng) -> Attention {
        assert!(dim % heads == 0, "the model dimension must be a multiple of the head count");
        Attention {
            q: Linear::new(g, dim, dim, true, rng),
            k: Linear::new(g, dim, dim, true, rng),
            v: Linear::new(g, dim, dim, true, rng),
            o: Linear::new(g, dim, dim, true, rng),
            heads,
            dim,
            causal: false,
        }
    }

    /// Attention with a causal mask, for language models.
    pub fn new_causal(g: &mut Graph, dim: usize, heads: usize, rng: &mut Rng) -> Attention {
        let mut attention = Attention::new(g, dim, heads, rng);
        attention.causal = true;
        attention
    }

    /// Splits [batch, tokens, dim] into [batch * heads, tokens, head_dim].
    fn split_heads(&self, g: &mut Graph, x: Var, batch: usize, tokens: usize) -> Var {
        let head_dim = self.dim / self.heads;
        let x4 = g.reshape(x, Shape::d4(batch, tokens, self.heads, head_dim));
        let swapped = g.permute4(x4, [0, 2, 1, 3]);
        g.reshape(swapped, Shape::d3(batch * self.heads, tokens, head_dim))
    }

    pub fn forward(&self, g: &mut Graph, x: Var) -> Var {
        let shape = g.shape(x);
        assert!(shape.ndim() == 3 && shape.dim(2) == self.dim, "Attention: input must be [batch, tokens, dim]");
        let batch = shape.dim(0);
        let tokens = shape.dim(1);
        let head_dim = self.dim / self.heads;
        let q = self.q.forward(g, x);
        let k = self.k.forward(g, x);
        let v = self.v.forward(g, x);
        let q = self.split_heads(g, q, batch, tokens);
        let k = self.split_heads(g, k, batch, tokens);
        let v = self.split_heads(g, v, batch, tokens);
        let mut scores = g.matmul_batched(q, k, false, true);
        if self.causal {
            // Adds a large negative number above the diagonal, the same [tokens, tokens] mask for every row.
            let mut mask = vec![0.0f32; tokens * tokens];
            for i in 0..tokens {
                for j in (i + 1)..tokens {
                    mask[i * tokens + j] = -1.0e9;
                }
            }
            let mask = g.input(Tensor::from_slice(Shape::d1(tokens * tokens), &mask, g.device));
            let flat = g.reshape(scores, Shape::d2(batch * self.heads, tokens * tokens));
            let masked = g.bcast_row(BinOp::Add, flat, mask);
            scores = g.reshape(masked, Shape::d3(batch * self.heads, tokens, tokens));
        }
        let weights = g.softmax(scores, 1.0 / (head_dim as f32).sqrt());
        let mixed = g.matmul_batched(weights, v, false, false);
        let mixed4 = g.reshape(mixed, Shape::d4(batch, self.heads, tokens, head_dim));
        let merged = g.permute4(mixed4, [0, 2, 1, 3]);
        let merged = g.reshape(merged, Shape::d3(batch, tokens, self.dim));
        self.o.forward(g, merged)
    }
}

/// A feed-forward block with a gated linear unit: down(glu(up(x))).
pub struct GluMlp {
    pub up: Linear,
    pub down: Linear,
}

impl GluMlp {
    /// `hidden` is the width after the gate; `up` produces twice that.
    pub fn new(g: &mut Graph, dim: usize, hidden: usize, rng: &mut Rng) -> GluMlp {
        GluMlp { up: Linear::new(g, dim, 2 * hidden, true, rng), down: Linear::new(g, hidden, dim, true, rng) }
    }

    pub fn forward(&self, g: &mut Graph, x: Var) -> Var {
        let h = self.up.forward(g, x);
        let gated = g.glu(h);
        self.down.forward(g, gated)
    }
}

/// A two-layer perceptron with SiLU in the middle.
pub struct Mlp {
    pub first: Linear,
    pub second: Linear,
}

impl Mlp {
    pub fn new(g: &mut Graph, in_dim: usize, hidden: usize, out_dim: usize, rng: &mut Rng) -> Mlp {
        Mlp { first: Linear::new(g, in_dim, hidden, true, rng), second: Linear::new(g, hidden, out_dim, true, rng) }
    }

    pub fn forward(&self, g: &mut Graph, x: Var) -> Var {
        let h = self.first.forward(g, x);
        let h = g.silu(h);
        self.second.forward(g, h)
    }
}

/// One-hot rows for class labels, as an [n, classes] tensor on `device`.
pub fn one_hot(labels: &[i32], classes: usize, device: rt_tensor::Device) -> Tensor {
    let mut data = vec![0.0f32; labels.len() * classes];
    for (i, &label) in labels.iter().enumerate() {
        assert!(label >= 0 && (label as usize) < classes, "label {} out of range", label);
        data[i * classes + label as usize] = 1.0;
    }
    Tensor::from_slice(Shape::d2(labels.len(), classes), &data, device)
}

/// The index of the largest value in each row of an [n, classes] tensor.
pub fn argmax_rows(values: &[f32], classes: usize) -> Vec<usize> {
    let mut out = Vec::with_capacity(values.len() / classes);
    for row in values.chunks(classes) {
        let mut best = 0;
        for c in 1..row.len() {
            if row[c] > row[best] {
                best = c;
            }
        }
        out.push(best);
    }
    out
}
