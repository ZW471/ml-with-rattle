//! Reverse-mode autograd over an arena of nodes.
//!
//! A `Graph` owns every tensor of one computation. Parameters are the first nodes and persist across
//! steps; every forward operation appends a node that remembers its inputs. `backward` walks the
//! nodes from last to first, so a node's gradient is complete before it is propagated, freeing each
//! intermediate value once it is no longer needed, and `reset` drops everything but the parameters.

use rt_tensor::{ops, BinOp, Device, Indices, ReduceOp, Shape, Tensor, UnOp};

/// A handle to a node of a `Graph`.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Var(pub usize);

enum Op {
    Leaf,
    Binary { op: BinOp, a: Var, b: Var },
    BcastRow { op: BinOp, a: Var, b: Var },
    BcastCol { op: BinOp, a: Var, b: Var },
    BcastMid { op: BinOp, a: Var, b: Var },
    Unary { op: UnOp, x: Var, p0: f32, p1: f32 },
    Glu { x: Var },
    MatMul { a: Var, b: Var, ta: bool, tb: bool },
    MatMulBatched { a: Var, b: Var, ta: bool, tb: bool },
    SumAll { x: Var },
    MeanAll { x: Var },
    SumRows { x: Var },
    SumCols { x: Var },
    SumMid { x: Var },
    Softmax { x: Var, scale: f32, causal: bool },
    CrossEntropy { logits: Var, labels: Indices, probs: Tensor },
    Attention { qkv: Var, heads: usize, scale: f32, weights: Tensor },
    Modulate { x: Var, cond: Var, scale_at: usize, shift_at: i64, base: f32 },
    LayerNorm { x: Var, mean: Tensor, rstd: Tensor },
    Transpose { x: Var },
    Permute4 { x: Var, perm: [usize; 4] },
    Reshape { x: Var },
    Gather { table: Var, idx: Indices },
    Patchify { x: Var, p: usize },
    Unpatchify { x: Var, p: usize },
}

struct Node {
    value: Tensor,
    grad: Option<Tensor>,
    op: Op,
    needs_grad: bool,
    /// Set by `backward` once the value has been dropped.
    freed: bool,
}

pub struct Graph {
    nodes: Vec<Node>,
    persistent: usize,
    pub device: Device,
}

impl Graph {
    pub fn new(device: Device) -> Graph {
        Graph { nodes: Vec::new(), persistent: 0, device }
    }

    fn push(&mut self, value: Tensor, op: Op, needs_grad: bool) -> Var {
        assert!(value.device() == self.device, "the graph's tensors must all be on {:?}", self.device);
        self.nodes.push(Node { value, grad: None, op, needs_grad, freed: false });
        Var(self.nodes.len() - 1)
    }

    /// A trainable parameter. Parameters must be created before any operation.
    pub fn param(&mut self, value: Tensor) -> Var {
        assert!(self.nodes.len() == self.persistent, "parameters must be created before the first operation");
        let value = self.on_device(value);
        let var = self.push(value, Op::Leaf, true);
        self.persistent += 1;
        var
    }

    /// A constant input of this step, such as a batch of data.
    pub fn input(&mut self, value: Tensor) -> Var {
        let value = self.on_device(value);
        self.push(value, Op::Leaf, false)
    }

    pub fn value(&self, v: Var) -> &Tensor {
        assert!(!self.nodes[v.0].freed, "node {} was freed by backward: read values before calling it", v.0);
        &self.nodes[v.0].value
    }

    pub fn shape(&self, v: Var) -> Shape {
        assert!(!self.nodes[v.0].freed, "node {} was freed by backward: read values before calling it", v.0);
        self.nodes[v.0].value.shape
    }

    pub fn grad(&self, v: Var) -> Option<&Tensor> {
        match &self.nodes[v.0].grad {
            Some(g) => Some(g),
            None => None,
        }
    }

    pub fn needs_grad(&self, v: Var) -> bool {
        self.nodes[v.0].needs_grad
    }

    pub fn param_count(&self) -> usize {
        self.persistent
    }

    /// The handles of all parameters.
    pub fn params(&self) -> Vec<Var> {
        (0..self.persistent).map(Var).collect()
    }

    /// The number of parameter values.
    pub fn parameter_values(&self) -> usize {
        let mut n = 0;
        for i in 0..self.persistent {
            n += self.nodes[i].value.numel();
        }
        n
    }

    /// Replaces a parameter's values.
    pub fn set_value(&mut self, v: Var, value: Tensor) {
        assert!(value.shape.same(&self.nodes[v.0].value.shape), "set_value: the shape changed");
        self.nodes[v.0].value = self.on_device(value);
    }

    /// `value` itself if it is already on the graph's device, otherwise a copy there.
    fn on_device(&self, value: Tensor) -> Tensor {
        if value.device() == self.device { value } else { value.to_device(self.device) }
    }

    /// Drops every node but the parameters, and their gradients.
    pub fn reset(&mut self) {
        self.nodes.truncate(self.persistent);
        for node in self.nodes.iter_mut() {
            node.grad = None;
        }
    }

    pub fn zero_grad(&mut self) {
        for node in self.nodes.iter_mut() {
            node.grad = None;
        }
    }

    /// Applies one Adam update to a parameter from its gradient, if it has one.
    pub fn adam_update(&mut self, v: Var, m: &mut Tensor, vel: &mut Tensor, lr: f32, b1: f32, b2: f32, eps: f32, wd: f32, c1: f32, c2: f32) {
        let node = &mut self.nodes[v.0];
        let grad = node.grad.take();
        if let Some(g) = grad {
            ops::adam_(&mut node.value, &g, m, vel, lr, b1, b2, eps, wd, c1, c2);
            node.grad = Some(g);
        }
    }

    fn accumulate(&mut self, v: Var, mut grad: Tensor) {
        let node = &mut self.nodes[v.0];
        assert!(grad.numel() == node.value.numel(), "a gradient has the wrong size");
        let existing = node.grad.take();
        match existing {
            Some(mut g) => {
                ops::axpy_(1.0, &grad, &mut g);
                node.grad = Some(g);
            }
            None => {
                grad.reshape_(node.value.shape);
                node.grad = Some(grad);
            }
        }
    }

    // ---------------------------------------------------------------- forward operations

    pub fn binary(&mut self, op: BinOp, a: Var, b: Var) -> Var {
        let value = ops::binary(op, &self.nodes[a.0].value, &self.nodes[b.0].value);
        let needs = self.nodes[a.0].needs_grad || self.nodes[b.0].needs_grad;
        self.push(value, Op::Binary { op, a, b }, needs)
    }

    pub fn add(&mut self, a: Var, b: Var) -> Var {
        self.binary(BinOp::Add, a, b)
    }

    pub fn sub(&mut self, a: Var, b: Var) -> Var {
        self.binary(BinOp::Sub, a, b)
    }

    pub fn mul(&mut self, a: Var, b: Var) -> Var {
        self.binary(BinOp::Mul, a, b)
    }

    pub fn div(&mut self, a: Var, b: Var) -> Var {
        self.binary(BinOp::Div, a, b)
    }

    /// a[.., c] op b[c]
    pub fn bcast_row(&mut self, op: BinOp, a: Var, b: Var) -> Var {
        let value = ops::binary_bcast_row(op, &self.nodes[a.0].value, &self.nodes[b.0].value);
        let needs = self.nodes[a.0].needs_grad || self.nodes[b.0].needs_grad;
        self.push(value, Op::BcastRow { op, a, b }, needs)
    }

    /// a[r, ..] op b[r]
    pub fn bcast_col(&mut self, op: BinOp, a: Var, b: Var) -> Var {
        let value = ops::binary_bcast_col(op, &self.nodes[a.0].value, &self.nodes[b.0].value);
        let needs = self.nodes[a.0].needs_grad || self.nodes[b.0].needs_grad;
        self.push(value, Op::BcastCol { op, a, b }, needs)
    }

    /// a[o, m, i] op b[o, i]
    pub fn bcast_mid(&mut self, op: BinOp, a: Var, b: Var) -> Var {
        let value = ops::binary_bcast_mid(op, &self.nodes[a.0].value, &self.nodes[b.0].value);
        let needs = self.nodes[a.0].needs_grad || self.nodes[b.0].needs_grad;
        self.push(value, Op::BcastMid { op, a, b }, needs)
    }

    pub fn unary(&mut self, op: UnOp, x: Var, p0: f32, p1: f32) -> Var {
        let value = ops::unary(op, &self.nodes[x.0].value, p0, p1);
        let needs = self.nodes[x.0].needs_grad;
        self.push(value, Op::Unary { op, x, p0, p1 }, needs)
    }

    pub fn relu(&mut self, x: Var) -> Var {
        self.unary(UnOp::Relu, x, 0.0, 0.0)
    }

    pub fn silu(&mut self, x: Var) -> Var {
        self.unary(UnOp::Silu, x, 0.0, 0.0)
    }

    pub fn sigmoid(&mut self, x: Var) -> Var {
        self.unary(UnOp::Sigmoid, x, 0.0, 0.0)
    }

    pub fn exp(&mut self, x: Var) -> Var {
        self.unary(UnOp::Exp, x, 0.0, 0.0)
    }

    pub fn square(&mut self, x: Var) -> Var {
        self.unary(UnOp::Square, x, 0.0, 0.0)
    }

    pub fn neg(&mut self, x: Var) -> Var {
        self.unary(UnOp::Neg, x, 0.0, 0.0)
    }

    pub fn scale(&mut self, x: Var, factor: f32) -> Var {
        self.unary(UnOp::Scale, x, factor, 0.0)
    }

    pub fn add_scalar(&mut self, x: Var, term: f32) -> Var {
        self.unary(UnOp::AddScalar, x, term, 0.0)
    }

    pub fn log(&mut self, x: Var) -> Var {
        self.unary(UnOp::Log, x, 0.0, 0.0)
    }

    pub fn tanh(&mut self, x: Var) -> Var {
        self.unary(UnOp::Tanh, x, 0.0, 0.0)
    }

    pub fn clamp(&mut self, x: Var, low: f32, high: f32) -> Var {
        self.unary(UnOp::Clamp, x, low, high)
    }

    /// Mean cross-entropy of `logits` [n, classes] against integer labels, as one fused op.
    pub fn cross_entropy(&mut self, logits: Var, labels: &[i32]) -> Var {
        let labels = Indices::new(labels.to_vec(), self.device);
        let (value, probs) = ops::cross_entropy(&self.nodes[logits.0].value, &labels);
        let needs = self.nodes[logits.0].needs_grad;
        self.push(value, Op::CrossEntropy { logits, labels, probs }, needs)
    }

    pub fn glu(&mut self, x: Var) -> Var {
        let value = ops::glu(&self.nodes[x.0].value);
        let needs = self.nodes[x.0].needs_grad;
        self.push(value, Op::Glu { x }, needs)
    }

    pub fn matmul(&mut self, a: Var, b: Var, ta: bool, tb: bool) -> Var {
        let value = ops::matmul(&self.nodes[a.0].value, &self.nodes[b.0].value, ta, tb);
        let needs = self.nodes[a.0].needs_grad || self.nodes[b.0].needs_grad;
        self.push(value, Op::MatMul { a, b, ta, tb }, needs)
    }

    pub fn matmul_batched(&mut self, a: Var, b: Var, ta: bool, tb: bool) -> Var {
        let value = ops::matmul_batched(&self.nodes[a.0].value, &self.nodes[b.0].value, ta, tb);
        let needs = self.nodes[a.0].needs_grad || self.nodes[b.0].needs_grad;
        self.push(value, Op::MatMulBatched { a, b, ta, tb }, needs)
    }

    /// The sum of all values, as a tensor of one element.
    pub fn sum_all(&mut self, x: Var) -> Var {
        let value = ops::sum_all_dev(&self.nodes[x.0].value, 1.0);
        let needs = self.nodes[x.0].needs_grad;
        self.push(value, Op::SumAll { x }, needs)
    }

    /// The mean of all values, as a tensor of one element.
    pub fn mean_all(&mut self, x: Var) -> Var {
        let n = self.nodes[x.0].value.numel();
        let value = ops::sum_all_dev(&self.nodes[x.0].value, 1.0 / n as f32);
        let needs = self.nodes[x.0].needs_grad;
        self.push(value, Op::MeanAll { x }, needs)
    }

    /// Sums the last dimension.
    pub fn sum_rows(&mut self, x: Var) -> Var {
        let value = ops::reduce_rows(ReduceOp::Sum, &self.nodes[x.0].value);
        let needs = self.nodes[x.0].needs_grad;
        self.push(value, Op::SumRows { x }, needs)
    }

    /// Sums every dimension but the last.
    pub fn sum_cols(&mut self, x: Var) -> Var {
        let value = ops::sum_cols(&self.nodes[x.0].value);
        let needs = self.nodes[x.0].needs_grad;
        self.push(value, Op::SumCols { x }, needs)
    }

    /// Sums the middle dimension of a 3-d tensor.
    pub fn sum_mid(&mut self, x: Var) -> Var {
        let value = ops::sum_mid(&self.nodes[x.0].value);
        let needs = self.nodes[x.0].needs_grad;
        self.push(value, Op::SumMid { x }, needs)
    }

    pub fn softmax(&mut self, x: Var, scale: f32) -> Var {
        let value = ops::softmax_rows(&self.nodes[x.0].value, scale);
        let needs = self.nodes[x.0].needs_grad;
        self.push(value, Op::Softmax { x, scale, causal: false }, needs)
    }

    /// softmax(x * scale) over the last dimension with the causal mask built in: `x` is
    /// [batch * tokens, tokens] and row i of each square block sees only columns 0..=i.
    pub fn softmax_causal(&mut self, x: Var, scale: f32) -> Var {
        let value = ops::softmax_causal(&self.nodes[x.0].value, scale);
        let needs = self.nodes[x.0].needs_grad;
        self.push(value, Op::Softmax { x, scale, causal: true }, needs)
    }

    /// Multi-head attention over a fused projection `qkv` [batch, tokens, 3 * dim] (the queries, keys
    /// and values of each token side by side), scaled by 1/sqrt(head_dim). Returns [batch, tokens, dim].
    /// One op, no copies or permutes; with `causal`, tokens only see earlier tokens.
    pub fn attention(&mut self, qkv: Var, heads: usize, causal: bool) -> Var {
        let dim = self.shape(qkv).cols() / 3;
        assert!(heads > 0 && dim % heads == 0, "attention: dim {} is not a multiple of {} heads", dim, heads);
        let scale = 1.0 / ((dim / heads) as f32).sqrt();
        let (value, weights) = ops::attention_fwd(&self.nodes[qkv.0].value, heads, scale, causal);
        let needs = self.nodes[qkv.0].needs_grad;
        self.push(value, Op::Attention { qkv, heads, scale, weights }, needs)
    }

    /// Normalizes each row of the last dimension, without an affine part.
    pub fn layernorm(&mut self, x: Var, eps: f32) -> Var {
        let (value, mean, rstd) = ops::layernorm_rows(&self.nodes[x.0].value, eps);
        let needs = self.nodes[x.0].needs_grad;
        self.push(value, Op::LayerNorm { x, mean, rstd }, needs)
    }

    pub fn transpose(&mut self, x: Var) -> Var {
        let value = ops::transpose(&self.nodes[x.0].value);
        let needs = self.nodes[x.0].needs_grad;
        self.push(value, Op::Transpose { x }, needs)
    }

    pub fn permute4(&mut self, x: Var, perm: [usize; 4]) -> Var {
        let value = ops::permute4(&self.nodes[x.0].value, perm);
        let needs = self.nodes[x.0].needs_grad;
        self.push(value, Op::Permute4 { x, perm }, needs)
    }

    /// adaLN modulation in one op: x [batch, tokens, dim] * (1 + cond[:, scale_at..+dim]) + cond[:, shift_at..+dim].
    /// `cond` is [batch, c] and holds every modulation vector of a block side by side, so one Linear
    /// produces them all; the offsets pick the shift and scale columns.
    pub fn modulate(&mut self, x: Var, cond: Var, shift_at: usize, scale_at: usize) -> Var {
        self.affine_mid(x, cond, scale_at, shift_at as i64, 1.0)
    }

    /// x [batch, tokens, dim] * cond[:, gate_at..+dim]: the gate of an adaLN-Zero branch.
    pub fn gate(&mut self, x: Var, cond: Var, gate_at: usize) -> Var {
        self.affine_mid(x, cond, gate_at, -1, 0.0)
    }

    fn affine_mid(&mut self, x: Var, cond: Var, scale_at: usize, shift_at: i64, base: f32) -> Var {
        let value = ops::modulate(&self.nodes[x.0].value, &self.nodes[cond.0].value, scale_at, shift_at, base);
        let needs = self.nodes[x.0].needs_grad || self.nodes[cond.0].needs_grad;
        self.push(value, Op::Modulate { x, cond, scale_at, shift_at, base }, needs)
    }

    /// The same values under another shape; on the GPU this is free (an alias, not a copy).
    pub fn reshape(&mut self, x: Var, shape: Shape) -> Var {
        let value = self.nodes[x.0].value.alias(shape);
        let needs = self.nodes[x.0].needs_grad;
        self.push(value, Op::Reshape { x }, needs)
    }

    /// Rows of `table` at `idx`.
    pub fn gather(&mut self, table: Var, idx: Indices) -> Var {
        let value = ops::gather_rows(&self.nodes[table.0].value, &idx);
        let needs = self.nodes[table.0].needs_grad;
        self.push(value, Op::Gather { table, idx }, needs)
    }

    pub fn patchify(&mut self, x: Var, p: usize) -> Var {
        let value = ops::patchify(&self.nodes[x.0].value, p);
        let needs = self.nodes[x.0].needs_grad;
        self.push(value, Op::Patchify { x, p }, needs)
    }

    pub fn unpatchify(&mut self, x: Var, channels: usize, h: usize, w: usize, p: usize) -> Var {
        let value = ops::unpatchify(&self.nodes[x.0].value, channels, h, w, p);
        let needs = self.nodes[x.0].needs_grad;
        self.push(value, Op::Unpatchify { x, p }, needs)
    }

    /// Mean squared error between two tensors of one shape.
    pub fn mse(&mut self, prediction: Var, target: Var) -> Var {
        let diff = self.sub(prediction, target);
        let squared = self.square(diff);
        self.mean_all(squared)
    }

    // ---------------------------------------------------------------- backward

    /// Computes the gradient of `loss` (a tensor of one element) with respect to every parameter. The
    /// values of intermediate nodes are freed along the way, once nothing needs them any more, so the
    /// peak memory stays near the forward pass's; parameters, inputs and the loss keep their values.
    /// Read any other value you need before calling this.
    pub fn backward(&mut self, loss: Var) {
        assert!(self.nodes[loss.0].value.numel() == 1, "backward needs a loss of one element");
        let seed = Tensor::full(Shape::d1(1), 1.0, self.device);
        self.accumulate(loss, seed);
        let mut id = loss.0 + 1;
        while id > 0 {
            id -= 1;
            if !self.nodes[id].needs_grad {
                continue;
            }
            let grad = self.nodes[id].grad.take();
            let grad = match grad {
                Some(g) => g,
                None => continue,
            };
            if id < self.persistent {
                // A parameter keeps its gradient for the optimizer.
                self.nodes[id].grad = Some(grad);
                continue;
            }
            let contributions = self.local_gradients(id, grad);
            for (var, contribution) in contributions {
                self.accumulate(var, contribution);
            }
            if id != loss.0 {
                // Every consumer of this node and the node itself have been processed.
                self.nodes[id].value = Tensor::from_vec(Shape::d1(0), Vec::new());
                self.nodes[id].freed = true;
            }
        }
    }

    /// The gradients that node `id` passes to its inputs, given its own gradient `dout`, which is
    /// handed on as it is (not copied) where the op only reshapes or adds.
    fn local_gradients(&mut self, id: usize, dout: Tensor) -> Vec<(Var, Tensor)> {
        let mut out: Vec<(Var, Tensor)> = Vec::new();
        let device = self.device;
        match &self.nodes[id].op {
            Op::Leaf => {}
            Op::Binary { op, a, b } => {
                let (op, a, b) = (*op, *a, *b);
                let na = self.nodes[a.0].needs_grad;
                let nb = self.nodes[b.0].needs_grad;
                let av = &self.nodes[a.0].value;
                let bv = &self.nodes[b.0].value;
                match op {
                    BinOp::Add => {
                        if na && nb {
                            out.push((a, dout.clone()));
                            out.push((b, dout));
                        } else if na {
                            out.push((a, dout));
                        } else if nb {
                            out.push((b, dout));
                        }
                    }
                    BinOp::Sub => {
                        if nb {
                            out.push((b, ops::unary(UnOp::Neg, &dout, 0.0, 0.0)));
                        }
                        if na {
                            out.push((a, dout));
                        }
                    }
                    BinOp::Mul => {
                        if na {
                            out.push((a, ops::mul(&dout, bv)));
                        }
                        if nb {
                            out.push((b, ops::mul(&dout, av)));
                        }
                    }
                    BinOp::Div => {
                        if na {
                            out.push((a, ops::div(&dout, bv)));
                        }
                        if nb {
                            let t = ops::mul(&dout, av);
                            let t = ops::div(&t, bv);
                            let t = ops::div(&t, bv);
                            out.push((b, ops::unary(UnOp::Neg, &t, 0.0, 0.0)));
                        }
                    }
                }
            }
            Op::BcastRow { op, a, b } => {
                let (op, a, b) = (*op, *a, *b);
                self.bcast_backward(op, a, b, dout, Broadcast::Row, &mut out);
            }
            Op::BcastCol { op, a, b } => {
                let (op, a, b) = (*op, *a, *b);
                self.bcast_backward(op, a, b, dout, Broadcast::Col, &mut out);
            }
            Op::BcastMid { op, a, b } => {
                let (op, a, b) = (*op, *a, *b);
                self.bcast_backward(op, a, b, dout, Broadcast::Mid, &mut out);
            }
            Op::Unary { op, x, p0, p1 } => {
                let (op, x, p0, p1) = (*op, *x, *p0, *p1);
                out.push((x, ops::unary_bwd(op, &dout, &self.nodes[x.0].value, p0, p1)));
            }
            Op::Glu { x } => {
                let x = *x;
                out.push((x, ops::glu_bwd(&dout, &self.nodes[x.0].value)));
            }
            Op::MatMul { a, b, ta, tb } => {
                let (a, b, ta, tb) = (*a, *b, *ta, *tb);
                let av = &self.nodes[a.0].value;
                let bv = &self.nodes[b.0].value;
                if self.nodes[a.0].needs_grad {
                    let da = if !ta { ops::matmul(&dout, bv, false, !tb) } else { ops::matmul(bv, &dout, tb, true) };
                    out.push((a, da));
                }
                if self.nodes[b.0].needs_grad {
                    let db = if !tb { ops::matmul(av, &dout, !ta, false) } else { ops::matmul(&dout, av, true, ta) };
                    out.push((b, db));
                }
            }
            Op::MatMulBatched { a, b, ta, tb } => {
                let (a, b, ta, tb) = (*a, *b, *ta, *tb);
                let av = &self.nodes[a.0].value;
                let bv = &self.nodes[b.0].value;
                let batch = av.shape.dim(0);
                if self.nodes[a.0].needs_grad {
                    // d op(A) = dC op(B)^T; stored transposed if ta.
                    let da = if !ta {
                        ops::matmul_batched(&dout, bv, false, !tb)
                    } else if bv.shape.ndim() == 3 {
                        ops::matmul_batched(bv, &dout, tb, true)
                    } else {
                        // Shared B: compute per batch against the shared matrix.
                        let t = ops::matmul_batched(&dout, bv, false, !tb);
                        ops::transpose(&t)
                    };
                    out.push((a, da));
                }
                if self.nodes[b.0].needs_grad {
                    if bv.shape.ndim() == 3 {
                        let db = if !tb { ops::matmul_batched(av, &dout, !ta, false) } else { ops::matmul_batched(&dout, av, true, ta) };
                        out.push((b, db));
                    } else {
                        // Shared B: sum the per-batch gradients.
                        let mut per_batch = if !tb { ops::matmul_batched(av, &dout, !ta, false) } else { ops::matmul_batched(&dout, av, true, ta) };
                        let rows = per_batch.shape.dim(1);
                        let cols = per_batch.shape.dim(2);
                        per_batch.reshape_(Shape::d2(batch, rows * cols));
                        let mut db = ops::sum_cols(&per_batch);
                        db.reshape_(Shape::d2(rows, cols));
                        out.push((b, db));
                    }
                }
            }
            Op::SumAll { x } => {
                let x = *x;
                out.push((x, ops::fill_from_scalar(self.nodes[x.0].value.shape, &dout, 1.0)));
            }
            Op::MeanAll { x } => {
                let x = *x;
                let n = self.nodes[x.0].value.numel();
                out.push((x, ops::fill_from_scalar(self.nodes[x.0].value.shape, &dout, 1.0 / n as f32)));
            }
            Op::SumRows { x } => {
                let x = *x;
                let zeros = Tensor::zeros(self.nodes[x.0].value.shape, device);
                out.push((x, ops::binary_bcast_col(BinOp::Add, &zeros, &dout)));
            }
            Op::SumCols { x } => {
                let x = *x;
                let zeros = Tensor::zeros(self.nodes[x.0].value.shape, device);
                out.push((x, ops::binary_bcast_row(BinOp::Add, &zeros, &dout)));
            }
            Op::SumMid { x } => {
                let x = *x;
                let zeros = Tensor::zeros(self.nodes[x.0].value.shape, device);
                out.push((x, ops::binary_bcast_mid(BinOp::Add, &zeros, &dout)));
            }
            Op::Softmax { x, scale, causal: _ } => {
                let (x, scale) = (*x, *scale);
                out.push((x, ops::softmax_rows_bwd(&dout, &self.nodes[id].value, scale)));
            }
            Op::CrossEntropy { logits, labels, probs } => {
                let logits = *logits;
                out.push((logits, ops::cross_entropy_bwd(&dout, probs, labels)));
            }
            Op::Attention { qkv, heads, scale, weights } => {
                let (qkv, heads, scale) = (*qkv, *heads, *scale);
                out.push((qkv, ops::attention_bwd(&dout, weights, &self.nodes[qkv.0].value, heads, scale)));
            }
            Op::Modulate { x, cond, scale_at, shift_at, base } => {
                let (x, cond, scale_at, shift_at, base) = (*x, *cond, *scale_at, *shift_at, *base);
                if self.nodes[x.0].needs_grad {
                    // dx = dout * (base + scale): the forward kernel without the shift.
                    out.push((x, ops::modulate(&dout, &self.nodes[cond.0].value, scale_at, -1, base)));
                }
                if self.nodes[cond.0].needs_grad {
                    let cond_shape = self.nodes[cond.0].value.shape;
                    out.push((cond, ops::modulate_bwd_cond(&dout, &self.nodes[x.0].value, cond_shape, scale_at, shift_at)));
                }
            }
            Op::LayerNorm { x, mean, rstd } => {
                let x = *x;
                out.push((x, ops::layernorm_rows_bwd(&dout, &self.nodes[x.0].value, mean, rstd)));
            }
            Op::Transpose { x } => {
                let x = *x;
                out.push((x, ops::transpose(&dout)));
            }
            Op::Permute4 { x, perm } => {
                let (x, perm) = (*x, *perm);
                out.push((x, ops::permute4(&dout, ops::inverse_perm(perm))));
            }
            Op::Reshape { x } => {
                let x = *x;
                let mut d = dout;
                d.reshape_(self.nodes[x.0].value.shape);
                out.push((x, d));
            }
            Op::Gather { table, idx } => {
                let table = *table;
                let mut dtable = Tensor::zeros(self.nodes[table.0].value.shape, device);
                ops::scatter_add_rows_(&mut dtable, &dout, idx);
                out.push((table, dtable));
            }
            Op::Patchify { x, p } => {
                let (x, p) = (*x, *p);
                let shape = self.nodes[x.0].value.shape;
                out.push((x, ops::unpatchify(&dout, shape.dim(1), shape.dim(2), shape.dim(3), p)));
            }
            Op::Unpatchify { x, p } => {
                let (x, p) = (*x, *p);
                out.push((x, ops::patchify(&dout, p)));
            }
        }
        out
    }

    /// The gradients of out = a op broadcast(b): for the small operand `b` (summed back to its shape)
    /// and for the big operand `a`, which receives `dout` itself when the op is an addition.
    fn bcast_backward(&self, op: BinOp, a: Var, b: Var, dout: Tensor, kind: Broadcast, out: &mut Vec<(Var, Tensor)>) {
        let av = &self.nodes[a.0].value;
        let bv = &self.nodes[b.0].value;
        if self.nodes[b.0].needs_grad {
            let db = match op {
                BinOp::Add => reduce(kind, &dout),
                BinOp::Sub => ops::unary(UnOp::Neg, &reduce(kind, &dout), 0.0, 0.0),
                BinOp::Mul => reduce(kind, &ops::mul(&dout, av)),
                BinOp::Div => {
                    let t = ops::mul(&dout, av);
                    let t = bcast(BinOp::Div, &t, bv, kind);
                    let t = bcast(BinOp::Div, &t, bv, kind);
                    ops::unary(UnOp::Neg, &reduce(kind, &t), 0.0, 0.0)
                }
            };
            out.push((b, db));
        }
        if self.nodes[a.0].needs_grad {
            let da = match op {
                BinOp::Add => dout,
                BinOp::Sub => dout,
                BinOp::Mul => bcast(BinOp::Mul, &dout, bv, kind),
                BinOp::Div => bcast(BinOp::Div, &dout, bv, kind),
            };
            out.push((a, da));
        }
    }
}

#[derive(Clone, Copy)]
enum Broadcast {
    Row,
    Col,
    Mid,
}

/// Applies `op`'s broadcast to `a` and the small operand `b`.
fn bcast(op: BinOp, a: &Tensor, b: &Tensor, kind: Broadcast) -> Tensor {
    match kind {
        Broadcast::Row => ops::binary_bcast_row(op, a, b),
        Broadcast::Col => ops::binary_bcast_col(op, a, b),
        Broadcast::Mid => ops::binary_bcast_mid(op, a, b),
    }
}

/// Sums `x` over the broadcast dimensions, back to the small operand's shape.
fn reduce(kind: Broadcast, x: &Tensor) -> Tensor {
    match kind {
        Broadcast::Row => ops::sum_cols(x),
        Broadcast::Col => ops::sum_rows(x),
        Broadcast::Mid => ops::sum_mid(x),
    }
}
