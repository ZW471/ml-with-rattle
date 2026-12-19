//! Reverse-mode autograd over an arena of nodes.
//!
//! A `Graph` owns every tensor of one computation. Parameters are the first nodes and persist across
//! steps; every forward operation appends a node that remembers its inputs. `backward` walks the
//! nodes from last to first, so a node's gradient is complete before it is propagated, and `reset`
//! drops everything but the parameters.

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
    Softmax { x: Var, scale: f32 },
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
        self.nodes.push(Node { value, grad: None, op, needs_grad });
        Var(self.nodes.len() - 1)
    }

    /// A trainable parameter. Parameters must be created before any operation.
    pub fn param(&mut self, value: Tensor) -> Var {
        assert!(self.nodes.len() == self.persistent, "parameters must be created before the first operation");
        let value = value.to_device(self.device);
        let var = self.push(value, Op::Leaf, true);
        self.persistent += 1;
        var
    }

    /// A constant input of this step, such as a batch of data.
    pub fn input(&mut self, value: Tensor) -> Var {
        let value = value.to_device(self.device);
        self.push(value, Op::Leaf, false)
    }

    pub fn value(&self, v: Var) -> &Tensor {
        &self.nodes[v.0].value
    }

    pub fn shape(&self, v: Var) -> Shape {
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
        self.nodes[v.0].value = value.to_device(self.device);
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

    /// Mean cross-entropy of `logits` [n, classes] against one-hot targets of the same shape.
    pub fn cross_entropy(&mut self, logits: Var, one_hot: Var) -> Var {
        let n = self.shape(logits).rows();
        let probabilities = self.softmax(logits, 1.0);
        let clamped = self.clamp(probabilities, 1.0e-12, 1.0);
        let log_probabilities = self.log(clamped);
        let picked = self.mul(log_probabilities, one_hot);
        let total = self.sum_all(picked);
        self.scale(total, -1.0 / n as f32)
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
        let total = ops::sum_all(&self.nodes[x.0].value);
        let value = Tensor::from_slice(Shape::d1(1), &[total], self.device);
        let needs = self.nodes[x.0].needs_grad;
        self.push(value, Op::SumAll { x }, needs)
    }

    /// The mean of all values, as a tensor of one element.
    pub fn mean_all(&mut self, x: Var) -> Var {
        let n = self.nodes[x.0].value.numel();
        let total = ops::sum_all(&self.nodes[x.0].value) / n as f32;
        let value = Tensor::from_slice(Shape::d1(1), &[total], self.device);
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
        self.push(value, Op::Softmax { x, scale }, needs)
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

    pub fn reshape(&mut self, x: Var, shape: Shape) -> Var {
        let value = self.nodes[x.0].value.reshape(shape);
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

    /// Computes the gradient of `loss` (a tensor of one element) with respect to every node that needs one.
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
            let contributions = self.local_gradients(id, &grad);
            for (var, contribution) in contributions {
                self.accumulate(var, contribution);
            }
            if id < self.persistent {
                self.nodes[id].grad = Some(grad);
            }
        }
    }

    /// The gradients that node `id` passes to its inputs, given its own gradient.
    fn local_gradients(&mut self, id: usize, dout: &Tensor) -> Vec<(Var, Tensor)> {
        let mut out: Vec<(Var, Tensor)> = Vec::new();
        let device = self.device;
        match &self.nodes[id].op {
            Op::Leaf => {}
            Op::Binary { op, a, b } => {
                let (op, a, b) = (*op, *a, *b);
                let av = &self.nodes[a.0].value;
                let bv = &self.nodes[b.0].value;
                match op {
                    BinOp::Add => {
                        if self.nodes[a.0].needs_grad {
                            out.push((a, dout.clone()));
                        }
                        if self.nodes[b.0].needs_grad {
                            out.push((b, dout.clone()));
                        }
                    }
                    BinOp::Sub => {
                        if self.nodes[a.0].needs_grad {
                            out.push((a, dout.clone()));
                        }
                        if self.nodes[b.0].needs_grad {
                            out.push((b, ops::unary(UnOp::Neg, dout, 0.0, 0.0)));
                        }
                    }
                    BinOp::Mul => {
                        if self.nodes[a.0].needs_grad {
                            out.push((a, ops::mul(dout, bv)));
                        }
                        if self.nodes[b.0].needs_grad {
                            out.push((b, ops::mul(dout, av)));
                        }
                    }
                    BinOp::Div => {
                        if self.nodes[a.0].needs_grad {
                            out.push((a, ops::div(dout, bv)));
                        }
                        if self.nodes[b.0].needs_grad {
                            let t = ops::mul(dout, av);
                            let t = ops::div(&t, bv);
                            let t = ops::div(&t, bv);
                            out.push((b, ops::unary(UnOp::Neg, &t, 0.0, 0.0)));
                        }
                    }
                }
            }
            Op::BcastRow { op, a, b } => {
                let (op, a, b) = (*op, *a, *b);
                let av = &self.nodes[a.0].value;
                let bv = &self.nodes[b.0].value;
                let (da, db_full) = bcast_gradients(op, dout, av, bv, Broadcast::Row);
                if self.nodes[a.0].needs_grad {
                    out.push((a, da));
                }
                if self.nodes[b.0].needs_grad {
                    out.push((b, ops::sum_cols(&db_full)));
                }
            }
            Op::BcastCol { op, a, b } => {
                let (op, a, b) = (*op, *a, *b);
                let av = &self.nodes[a.0].value;
                let bv = &self.nodes[b.0].value;
                let (da, db_full) = bcast_gradients(op, dout, av, bv, Broadcast::Col);
                if self.nodes[a.0].needs_grad {
                    out.push((a, da));
                }
                if self.nodes[b.0].needs_grad {
                    out.push((b, ops::sum_rows(&db_full)));
                }
            }
            Op::BcastMid { op, a, b } => {
                let (op, a, b) = (*op, *a, *b);
                let av = &self.nodes[a.0].value;
                let bv = &self.nodes[b.0].value;
                let (da, db_full) = bcast_gradients(op, dout, av, bv, Broadcast::Mid);
                if self.nodes[a.0].needs_grad {
                    out.push((a, da));
                }
                if self.nodes[b.0].needs_grad {
                    out.push((b, ops::sum_mid(&db_full)));
                }
            }
            Op::Unary { op, x, p0, p1 } => {
                let (op, x, p0, p1) = (*op, *x, *p0, *p1);
                out.push((x, ops::unary_bwd(op, dout, &self.nodes[x.0].value, p0, p1)));
            }
            Op::Glu { x } => {
                let x = *x;
                out.push((x, ops::glu_bwd(dout, &self.nodes[x.0].value)));
            }
            Op::MatMul { a, b, ta, tb } => {
                let (a, b, ta, tb) = (*a, *b, *ta, *tb);
                let av = &self.nodes[a.0].value;
                let bv = &self.nodes[b.0].value;
                if self.nodes[a.0].needs_grad {
                    let da = if !ta { ops::matmul(dout, bv, false, !tb) } else { ops::matmul(bv, dout, tb, true) };
                    out.push((a, da));
                }
                if self.nodes[b.0].needs_grad {
                    let db = if !tb { ops::matmul(av, dout, !ta, false) } else { ops::matmul(dout, av, true, ta) };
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
                        ops::matmul_batched(dout, bv, false, !tb)
                    } else if bv.shape.ndim() == 3 {
                        ops::matmul_batched(bv, dout, tb, true)
                    } else {
                        // Shared B: compute per batch against the shared matrix.
                        let t = ops::matmul_batched(dout, bv, false, !tb);
                        ops::transpose(&t)
                    };
                    out.push((a, da));
                }
                if self.nodes[b.0].needs_grad {
                    if bv.shape.ndim() == 3 {
                        let db = if !tb { ops::matmul_batched(av, dout, !ta, false) } else { ops::matmul_batched(dout, av, true, ta) };
                        out.push((b, db));
                    } else {
                        // Shared B: sum the per-batch gradients.
                        let mut per_batch = if !tb { ops::matmul_batched(av, dout, !ta, false) } else { ops::matmul_batched(dout, av, true, ta) };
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
                let d = ops::sum_all(dout);
                out.push((x, Tensor::full(self.nodes[x.0].value.shape, d, device)));
            }
            Op::MeanAll { x } => {
                let x = *x;
                let n = self.nodes[x.0].value.numel();
                let d = ops::sum_all(dout) / n as f32;
                out.push((x, Tensor::full(self.nodes[x.0].value.shape, d, device)));
            }
            Op::SumRows { x } => {
                let x = *x;
                let zeros = Tensor::zeros(self.nodes[x.0].value.shape, device);
                out.push((x, ops::binary_bcast_col(BinOp::Add, &zeros, dout)));
            }
            Op::SumCols { x } => {
                let x = *x;
                let zeros = Tensor::zeros(self.nodes[x.0].value.shape, device);
                out.push((x, ops::binary_bcast_row(BinOp::Add, &zeros, dout)));
            }
            Op::SumMid { x } => {
                let x = *x;
                let zeros = Tensor::zeros(self.nodes[x.0].value.shape, device);
                out.push((x, ops::binary_bcast_mid(BinOp::Add, &zeros, dout)));
            }
            Op::Softmax { x, scale } => {
                let (x, scale) = (*x, *scale);
                out.push((x, ops::softmax_rows_bwd(dout, &self.nodes[id].value, scale)));
            }
            Op::LayerNorm { x, mean, rstd } => {
                let x = *x;
                out.push((x, ops::layernorm_rows_bwd(dout, &self.nodes[x.0].value, mean, rstd)));
            }
            Op::Transpose { x } => {
                let x = *x;
                out.push((x, ops::transpose(dout)));
            }
            Op::Permute4 { x, perm } => {
                let (x, perm) = (*x, *perm);
                out.push((x, ops::permute4(dout, ops::inverse_perm(perm))));
            }
            Op::Reshape { x } => {
                let x = *x;
                let mut d = dout.clone();
                d.reshape_(self.nodes[x.0].value.shape);
                out.push((x, d));
            }
            Op::Gather { table, idx } => {
                let table = *table;
                let mut dtable = Tensor::zeros(self.nodes[table.0].value.shape, device);
                ops::scatter_add_rows_(&mut dtable, dout, idx);
                out.push((table, dtable));
            }
            Op::Patchify { x, p } => {
                let (x, p) = (*x, *p);
                let shape = self.nodes[x.0].value.shape;
                out.push((x, ops::unpatchify(dout, shape.dim(1), shape.dim(2), shape.dim(3), p)));
            }
            Op::Unpatchify { x, p } => {
                let (x, p) = (*x, *p);
                out.push((x, ops::patchify(dout, p)));
            }
        }
        out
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

/// For out = a op broadcast(b): the gradient for `a`, and the gradient for `b` before it is summed
/// back to b's shape.
fn bcast_gradients(op: BinOp, dout: &Tensor, a: &Tensor, b: &Tensor, kind: Broadcast) -> (Tensor, Tensor) {
    match op {
        BinOp::Add => (dout.clone(), dout.clone()),
        BinOp::Sub => (dout.clone(), ops::unary(UnOp::Neg, dout, 0.0, 0.0)),
        BinOp::Mul => (bcast(BinOp::Mul, dout, b, kind), ops::mul(dout, a)),
        BinOp::Div => {
            let da = bcast(BinOp::Div, dout, b, kind);
            let t = ops::mul(dout, a);
            let t = bcast(BinOp::Div, &t, b, kind);
            let t = bcast(BinOp::Div, &t, b, kind);
            (da, ops::unary(UnOp::Neg, &t, 0.0, 0.0))
        }
    }
}
