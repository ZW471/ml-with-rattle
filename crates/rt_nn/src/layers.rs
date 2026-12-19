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

/// Multi-head self-attention over [batch, tokens, dim]: one projection to queries, keys and values
/// side by side, the attention itself as a single graph op (no copies), and an output projection.
pub struct Attention {
    pub qkv: Linear,
    pub o: Linear,
    pub heads: usize,
    pub dim: usize,
    /// Whether each token may only attend to itself and earlier tokens.
    pub causal: bool,
}

impl Attention {
    pub fn new(g: &mut Graph, dim: usize, heads: usize, rng: &mut Rng) -> Attention {
        assert!(dim % heads == 0, "the model dimension must be a multiple of the head count");
        Attention { qkv: Linear::new(g, dim, 3 * dim, true, rng), o: Linear::new(g, dim, dim, true, rng), heads, dim, causal: false }
    }

    /// Attention with a causal mask, for language models.
    pub fn new_causal(g: &mut Graph, dim: usize, heads: usize, rng: &mut Rng) -> Attention {
        let mut attention = Attention::new(g, dim, heads, rng);
        attention.causal = true;
        attention
    }

    pub fn forward(&self, g: &mut Graph, x: Var) -> Var {
        let shape = g.shape(x);
        assert!(shape.ndim() == 3 && shape.dim(2) == self.dim, "Attention: input must be [batch, tokens, dim]");
        let qkv = self.qkv.forward(g, x);
        let mixed = g.attention(qkv, self.heads, self.causal);
        self.o.forward(g, mixed)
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
