//! Tensor operations. Each checks shapes and devices, allocates its result, and dispatches to the
//! CPU kernels or the CUDA shim.

use crate::cpu;
use crate::cuda;
use crate::{Device, Indices, Shape, Storage, Tensor};

/// An elementwise binary operation.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
}

impl BinOp {
    /// The code the CUDA shim uses.
    pub fn code(self) -> i32 {
        match self {
            BinOp::Add => 0,
            BinOp::Sub => 1,
            BinOp::Mul => 2,
            BinOp::Div => 3,
        }
    }
}

/// An elementwise unary operation. `Scale`, `AddScalar` and `Pow` take `p0`; `Clamp` takes `p0..=p1`.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum UnOp {
    Neg,
    Exp,
    Log,
    Sqrt,
    Rsqrt,
    Square,
    Relu,
    Silu,
    Tanh,
    Sin,
    Cos,
    Scale,
    AddScalar,
    Pow,
    Clamp,
    Abs,
    Sigmoid,
    Recip,
}

impl UnOp {
    pub fn code(self) -> i32 {
        match self {
            UnOp::Neg => 0,
            UnOp::Exp => 1,
            UnOp::Log => 2,
            UnOp::Sqrt => 3,
            UnOp::Rsqrt => 4,
            UnOp::Square => 5,
            UnOp::Relu => 6,
            UnOp::Silu => 7,
            UnOp::Tanh => 8,
            UnOp::Sin => 9,
            UnOp::Cos => 10,
            UnOp::Scale => 11,
            UnOp::AddScalar => 12,
            UnOp::Pow => 13,
            UnOp::Clamp => 14,
            UnOp::Abs => 15,
            UnOp::Sigmoid => 16,
            UnOp::Recip => 17,
        }
    }
}

/// A reduction over the last dimension.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum ReduceOp {
    Sum,
    Max,
    Mean,
    SumSq,
}

impl ReduceOp {
    pub fn code(self) -> i32 {
        match self {
            ReduceOp::Sum => 0,
            ReduceOp::Max => 1,
            ReduceOp::Mean => 2,
            ReduceOp::SumSq => 3,
        }
    }
}

fn same_device(a: &Tensor, b: &Tensor, what: &str) {
    assert!(a.device() == b.device(), "{}: the tensors are on different devices", what);
}

/// An output tensor whose values are about to be overwritten.
fn output(shape: Shape, device: Device) -> Tensor {
    match device {
        Device::Cpu => Tensor { shape, storage: Storage::Cpu(vec![0.0f32; shape.numel()]) },
        Device::Cuda => Tensor { shape, storage: Storage::Cuda(cuda::DevBuf::alloc(shape.numel() * 4)) },
    }
}

/// The shape of every dimension but the last.
fn leading(shape: &Shape) -> Shape {
    if shape.ndim() == 1 {
        Shape::d1(1)
    } else {
        let dims = shape.dims();
        Shape::new(&dims[..dims.len() - 1])
    }
}

// ---------------------------------------------------------------- elementwise

/// a op b, elementwise, for equal shapes.
pub fn binary(op: BinOp, a: &Tensor, b: &Tensor) -> Tensor {
    same_device(a, b, "binary");
    assert!(a.shape.same(&b.shape), "binary: shapes {} and {} differ", a.shape.text(), b.shape.text());
    let mut out = output(a.shape, a.device());
    let n = a.numel();
    match (&mut out.storage, &a.storage, &b.storage) {
        (Storage::Cpu(o), Storage::Cpu(x), Storage::Cpu(y)) => cpu::binary(op, o, x, y),
        (Storage::Cuda(o), Storage::Cuda(x), Storage::Cuda(y)) => cuda::binary(op.code(), o.ptr, x.ptr, y.ptr, n),
        _ => panic!("binary: mixed devices"),
    }
    out
}

pub fn add(a: &Tensor, b: &Tensor) -> Tensor {
    binary(BinOp::Add, a, b)
}

pub fn sub(a: &Tensor, b: &Tensor) -> Tensor {
    binary(BinOp::Sub, a, b)
}

pub fn mul(a: &Tensor, b: &Tensor) -> Tensor {
    binary(BinOp::Mul, a, b)
}

pub fn div(a: &Tensor, b: &Tensor) -> Tensor {
    binary(BinOp::Div, a, b)
}

/// a[.., c] op b[c]: `b` has the length of a's last dimension.
pub fn binary_bcast_row(op: BinOp, a: &Tensor, b: &Tensor) -> Tensor {
    same_device(a, b, "binary_bcast_row");
    let rows = a.shape.rows();
    let cols = a.shape.cols();
    assert!(b.numel() == cols, "binary_bcast_row: b has {} values, a has {} columns", b.numel(), cols);
    let mut out = output(a.shape, a.device());
    match (&mut out.storage, &a.storage, &b.storage) {
        (Storage::Cpu(o), Storage::Cpu(x), Storage::Cpu(y)) => cpu::binary_bcast_row(op, o, x, y, rows, cols),
        (Storage::Cuda(o), Storage::Cuda(x), Storage::Cuda(y)) => cuda::binary_bcast_row(op.code(), o.ptr, x.ptr, y.ptr, rows, cols),
        _ => panic!("binary_bcast_row: mixed devices"),
    }
    out
}

/// a[r, ..] op b[r]: `b` has one value per row of `a` (all dimensions but the last).
pub fn binary_bcast_col(op: BinOp, a: &Tensor, b: &Tensor) -> Tensor {
    same_device(a, b, "binary_bcast_col");
    let rows = a.shape.rows();
    let cols = a.shape.cols();
    assert!(b.numel() == rows, "binary_bcast_col: b has {} values, a has {} rows", b.numel(), rows);
    let mut out = output(a.shape, a.device());
    match (&mut out.storage, &a.storage, &b.storage) {
        (Storage::Cpu(o), Storage::Cpu(x), Storage::Cpu(y)) => cpu::binary_bcast_col(op, o, x, y, rows, cols),
        (Storage::Cuda(o), Storage::Cuda(x), Storage::Cuda(y)) => cuda::binary_bcast_col(op.code(), o.ptr, x.ptr, y.ptr, rows, cols),
        _ => panic!("binary_bcast_col: mixed devices"),
    }
    out
}

/// a[o, m, i] op b[o, i]: `a` is 3-d, `b` is [outer, inner].
pub fn binary_bcast_mid(op: BinOp, a: &Tensor, b: &Tensor) -> Tensor {
    same_device(a, b, "binary_bcast_mid");
    assert!(a.shape.ndim() == 3, "binary_bcast_mid: a must be 3-d");
    let outer = a.shape.dim(0);
    let mid = a.shape.dim(1);
    let inner = a.shape.dim(2);
    assert!(b.numel() == outer * inner, "binary_bcast_mid: b must be [outer, inner]");
    let mut out = output(a.shape, a.device());
    match (&mut out.storage, &a.storage, &b.storage) {
        (Storage::Cpu(o), Storage::Cpu(x), Storage::Cpu(y)) => cpu::binary_bcast_mid(op, o, x, y, outer, mid, inner),
        (Storage::Cuda(o), Storage::Cuda(x), Storage::Cuda(y)) => cuda::binary_bcast_mid(op.code(), o.ptr, x.ptr, y.ptr, outer, mid, inner),
        _ => panic!("binary_bcast_mid: mixed devices"),
    }
    out
}

/// f(x) elementwise.
pub fn unary(op: UnOp, x: &Tensor, p0: f32, p1: f32) -> Tensor {
    let mut out = output(x.shape, x.device());
    let n = x.numel();
    match (&mut out.storage, &x.storage) {
        (Storage::Cpu(o), Storage::Cpu(v)) => cpu::unary(op, o, v, p0, p1),
        (Storage::Cuda(o), Storage::Cuda(v)) => cuda::unary(op.code(), o.ptr, v.ptr, n, p0, p1),
        _ => panic!("unary: mixed devices"),
    }
    out
}

/// dout * f'(x) elementwise.
pub fn unary_bwd(op: UnOp, dout: &Tensor, x: &Tensor, p0: f32, p1: f32) -> Tensor {
    same_device(dout, x, "unary_bwd");
    assert!(dout.numel() == x.numel(), "unary_bwd: sizes differ");
    let mut out = output(x.shape, x.device());
    let n = x.numel();
    match (&mut out.storage, &dout.storage, &x.storage) {
        (Storage::Cpu(o), Storage::Cpu(d), Storage::Cpu(v)) => cpu::unary_bwd(op, o, d, v, p0, p1),
        (Storage::Cuda(o), Storage::Cuda(d), Storage::Cuda(v)) => cuda::unary_bwd(op.code(), o.ptr, d.ptr, v.ptr, n, p0, p1),
        _ => panic!("unary_bwd: mixed devices"),
    }
    out
}

pub fn relu(x: &Tensor) -> Tensor {
    unary(UnOp::Relu, x, 0.0, 0.0)
}

pub fn silu(x: &Tensor) -> Tensor {
    unary(UnOp::Silu, x, 0.0, 0.0)
}

pub fn exp(x: &Tensor) -> Tensor {
    unary(UnOp::Exp, x, 0.0, 0.0)
}

pub fn square(x: &Tensor) -> Tensor {
    unary(UnOp::Square, x, 0.0, 0.0)
}

pub fn scale(x: &Tensor, factor: f32) -> Tensor {
    unary(UnOp::Scale, x, factor, 0.0)
}

pub fn add_scalar(x: &Tensor, term: f32) -> Tensor {
    unary(UnOp::AddScalar, x, term, 0.0)
}

/// Gated linear unit over the last dimension: x is [.., 2c], out is [.., c].
pub fn glu(x: &Tensor) -> Tensor {
    let rows = x.shape.rows();
    let cols2 = x.shape.cols();
    assert!(cols2 % 2 == 0, "glu: the last dimension must be even");
    let cols = cols2 / 2;
    let mut dims = x.shape.to_vec();
    let last = dims.len() - 1;
    dims[last] = cols;
    let mut out = output(Shape::new(&dims), x.device());
    match (&mut out.storage, &x.storage) {
        (Storage::Cpu(o), Storage::Cpu(v)) => cpu::glu(o, v, rows, cols),
        (Storage::Cuda(o), Storage::Cuda(v)) => cuda::glu(o.ptr, v.ptr, rows, cols),
        _ => panic!("glu: mixed devices"),
    }
    out
}

/// The gradient of `glu` with respect to its input.
pub fn glu_bwd(dout: &Tensor, x: &Tensor) -> Tensor {
    same_device(dout, x, "glu_bwd");
    let rows = x.shape.rows();
    let cols = x.shape.cols() / 2;
    assert!(dout.numel() == rows * cols, "glu_bwd: sizes differ");
    let mut out = output(x.shape, x.device());
    match (&mut out.storage, &dout.storage, &x.storage) {
        (Storage::Cpu(o), Storage::Cpu(d), Storage::Cpu(v)) => cpu::glu_bwd(o, d, v, rows, cols),
        (Storage::Cuda(o), Storage::Cuda(d), Storage::Cuda(v)) => cuda::glu_bwd(o.ptr, d.ptr, v.ptr, rows, cols),
        _ => panic!("glu_bwd: mixed devices"),
    }
    out
}

/// y += a * x, in place.
pub fn axpy_(a: f32, x: &Tensor, y: &mut Tensor) {
    same_device(x, y, "axpy_");
    assert!(x.numel() == y.numel(), "axpy_: sizes differ");
    let n = x.numel();
    match (&mut y.storage, &x.storage) {
        (Storage::Cpu(yv), Storage::Cpu(xv)) => cpu::axpy(a, xv, yv),
        (Storage::Cuda(yv), Storage::Cuda(xv)) => cuda::axpy(a, xv.ptr, yv.ptr, n),
        _ => panic!("axpy_: mixed devices"),
    }
}

// ---------------------------------------------------------------- matrix products

/// op(a)[m, k] times op(b)[k, n] for 2-d operands; `trans_a` means `a` is stored as [k, m].
pub fn matmul(a: &Tensor, b: &Tensor, trans_a: bool, trans_b: bool) -> Tensor {
    same_device(a, b, "matmul");
    assert!(a.shape.ndim() == 2 && b.shape.ndim() == 2, "matmul: operands must be 2-d");
    let (m, k) = if trans_a { (a.shape.dim(1), a.shape.dim(0)) } else { (a.shape.dim(0), a.shape.dim(1)) };
    let (kb, n) = if trans_b { (b.shape.dim(1), b.shape.dim(0)) } else { (b.shape.dim(0), b.shape.dim(1)) };
    assert!(k == kb, "matmul: inner dimensions {} and {} differ", k, kb);
    let mut out = output(Shape::d2(m, n), a.device());
    match (&mut out.storage, &a.storage, &b.storage) {
        (Storage::Cpu(o), Storage::Cpu(x), Storage::Cpu(y)) => cpu::gemm(trans_a, trans_b, m, n, k, 1.0, x, y, 0.0, o),
        (Storage::Cuda(o), Storage::Cuda(x), Storage::Cuda(y)) => cuda::gemm(trans_a, trans_b, m, n, k, 1.0, x.ptr, y.ptr, 0.0, o.ptr),
        _ => panic!("matmul: mixed devices"),
    }
    out
}

/// Batched product: `a` is [batch, m, k] (or [batch, k, m] when transposed), `b` is [batch, k, n]
/// (or [batch, n, k]), or a 2-d matrix shared by every batch. The result is [batch, m, n].
pub fn matmul_batched(a: &Tensor, b: &Tensor, trans_a: bool, trans_b: bool) -> Tensor {
    same_device(a, b, "matmul_batched");
    assert!(a.shape.ndim() == 3, "matmul_batched: a must be 3-d");
    let batch = a.shape.dim(0);
    let (m, k) = if trans_a { (a.shape.dim(2), a.shape.dim(1)) } else { (a.shape.dim(1), a.shape.dim(2)) };
    let (b_rows, b_cols, stride_b) = if b.shape.ndim() == 3 {
        assert!(b.shape.dim(0) == batch, "matmul_batched: batch sizes differ");
        (b.shape.dim(1), b.shape.dim(2), b.shape.dim(1) * b.shape.dim(2))
    } else {
        assert!(b.shape.ndim() == 2, "matmul_batched: b must be 2-d or 3-d");
        (b.shape.dim(0), b.shape.dim(1), 0)
    };
    let (kb, n) = if trans_b { (b_cols, b_rows) } else { (b_rows, b_cols) };
    assert!(k == kb, "matmul_batched: inner dimensions {} and {} differ", k, kb);
    let mut out = output(Shape::d3(batch, m, n), a.device());
    match (&mut out.storage, &a.storage, &b.storage) {
        (Storage::Cpu(o), Storage::Cpu(x), Storage::Cpu(y)) => {
            cpu::gemm_batched(trans_a, trans_b, m, n, k, 1.0, x, m * k, y, stride_b, 0.0, o, m * n, batch)
        }
        (Storage::Cuda(o), Storage::Cuda(x), Storage::Cuda(y)) => {
            cuda::gemm_batched(trans_a, trans_b, m, n, k, 1.0, x.ptr, m * k, y.ptr, stride_b, 0.0, o.ptr, m * n, batch)
        }
        _ => panic!("matmul_batched: mixed devices"),
    }
    out
}

// ---------------------------------------------------------------- reductions

/// Reduces the last dimension; the result has every other dimension.
pub fn reduce_rows(op: ReduceOp, x: &Tensor) -> Tensor {
    let rows = x.shape.rows();
    let cols = x.shape.cols();
    let mut out = output(leading(&x.shape), x.device());
    match (&mut out.storage, &x.storage) {
        (Storage::Cpu(o), Storage::Cpu(v)) => cpu::reduce_rows(op, o, v, rows, cols),
        (Storage::Cuda(o), Storage::Cuda(v)) => cuda::reduce_rows(op.code(), o.ptr, v.ptr, rows, cols),
        _ => panic!("reduce_rows: mixed devices"),
    }
    out
}

pub fn sum_rows(x: &Tensor) -> Tensor {
    reduce_rows(ReduceOp::Sum, x)
}

pub fn mean_rows(x: &Tensor) -> Tensor {
    reduce_rows(ReduceOp::Mean, x)
}

/// Sums over every dimension but the last: the result has the last dimension's length.
pub fn sum_cols(x: &Tensor) -> Tensor {
    let rows = x.shape.rows();
    let cols = x.shape.cols();
    let mut out = output(Shape::d1(cols), x.device());
    match (&mut out.storage, &x.storage) {
        (Storage::Cpu(o), Storage::Cpu(v)) => cpu::reduce_cols_sum(o, v, rows, cols),
        (Storage::Cuda(o), Storage::Cuda(v)) => cuda::reduce_cols_sum(o.ptr, v.ptr, rows, cols),
        _ => panic!("sum_cols: mixed devices"),
    }
    out
}

/// x is [outer, mid, inner]: sums over mid, giving [outer, inner].
pub fn sum_mid(x: &Tensor) -> Tensor {
    assert!(x.shape.ndim() == 3, "sum_mid: x must be 3-d");
    let outer = x.shape.dim(0);
    let mid = x.shape.dim(1);
    let inner = x.shape.dim(2);
    let mut out = output(Shape::d2(outer, inner), x.device());
    match (&mut out.storage, &x.storage) {
        (Storage::Cpu(o), Storage::Cpu(v)) => cpu::reduce_mid_sum(o, v, outer, mid, inner),
        (Storage::Cuda(o), Storage::Cuda(v)) => cuda::reduce_mid_sum(o.ptr, v.ptr, outer, mid, inner),
        _ => panic!("sum_mid: mixed devices"),
    }
    out
}

/// The sum of all values, on the host.
pub fn sum_all(x: &Tensor) -> f32 {
    match &x.storage {
        Storage::Cpu(v) => cpu::sum_all(v),
        Storage::Cuda(v) => cuda::sum_all(v.ptr, x.numel()),
    }
}

/// softmax(x * scale) over the last dimension.
pub fn softmax_rows(x: &Tensor, scale: f32) -> Tensor {
    let rows = x.shape.rows();
    let cols = x.shape.cols();
    let mut out = output(x.shape, x.device());
    match (&mut out.storage, &x.storage) {
        (Storage::Cpu(o), Storage::Cpu(v)) => cpu::softmax_rows(o, v, rows, cols, scale),
        (Storage::Cuda(o), Storage::Cuda(v)) => cuda::softmax_rows(o.ptr, v.ptr, rows, cols, scale),
        _ => panic!("softmax_rows: mixed devices"),
    }
    out
}

/// The gradient of `softmax_rows` given its output `y`.
pub fn softmax_rows_bwd(dout: &Tensor, y: &Tensor, scale: f32) -> Tensor {
    same_device(dout, y, "softmax_rows_bwd");
    let rows = y.shape.rows();
    let cols = y.shape.cols();
    let mut out = output(y.shape, y.device());
    match (&mut out.storage, &dout.storage, &y.storage) {
        (Storage::Cpu(o), Storage::Cpu(d), Storage::Cpu(v)) => cpu::softmax_rows_bwd(o, d, v, rows, cols, scale),
        (Storage::Cuda(o), Storage::Cuda(d), Storage::Cuda(v)) => cuda::softmax_rows_bwd(o.ptr, d.ptr, v.ptr, rows, cols, scale),
        _ => panic!("softmax_rows_bwd: mixed devices"),
    }
    out
}

/// Normalizes each row to mean 0 and variance 1 (no affine part); also returns the means and the
/// reciprocal standard deviations, which the backward pass needs.
pub fn layernorm_rows(x: &Tensor, eps: f32) -> (Tensor, Tensor, Tensor) {
    let rows = x.shape.rows();
    let cols = x.shape.cols();
    let mut out = output(x.shape, x.device());
    let mut mean = output(Shape::d1(rows), x.device());
    let mut rstd = output(Shape::d1(rows), x.device());
    match (&mut out.storage, &mut mean.storage, &mut rstd.storage, &x.storage) {
        (Storage::Cpu(o), Storage::Cpu(mu), Storage::Cpu(rs), Storage::Cpu(v)) => cpu::layernorm_rows(o, mu, rs, v, rows, cols, eps),
        (Storage::Cuda(o), Storage::Cuda(mu), Storage::Cuda(rs), Storage::Cuda(v)) => {
            cuda::layernorm_rows(o.ptr, mu.ptr, rs.ptr, v.ptr, rows, cols, eps)
        }
        _ => panic!("layernorm_rows: mixed devices"),
    }
    (out, mean, rstd)
}

pub fn layernorm_rows_bwd(dout: &Tensor, x: &Tensor, mean: &Tensor, rstd: &Tensor) -> Tensor {
    same_device(dout, x, "layernorm_rows_bwd");
    let rows = x.shape.rows();
    let cols = x.shape.cols();
    let mut out = output(x.shape, x.device());
    match (&mut out.storage, &dout.storage, &x.storage, &mean.storage, &rstd.storage) {
        (Storage::Cpu(o), Storage::Cpu(d), Storage::Cpu(v), Storage::Cpu(mu), Storage::Cpu(rs)) => {
            cpu::layernorm_rows_bwd(o, d, v, mu, rs, rows, cols)
        }
        (Storage::Cuda(o), Storage::Cuda(d), Storage::Cuda(v), Storage::Cuda(mu), Storage::Cuda(rs)) => {
            cuda::layernorm_rows_bwd(o.ptr, d.ptr, v.ptr, mu.ptr, rs.ptr, rows, cols)
        }
        _ => panic!("layernorm_rows_bwd: mixed devices"),
    }
    out
}

// ---------------------------------------------------------------- layout

/// Swaps the last two dimensions of a 2-d or 3-d tensor.
pub fn transpose(x: &Tensor) -> Tensor {
    let (batch, r, c, shape) = if x.shape.ndim() == 2 {
        (1, x.shape.dim(0), x.shape.dim(1), Shape::d2(x.shape.dim(1), x.shape.dim(0)))
    } else {
        assert!(x.shape.ndim() == 3, "transpose: x must be 2-d or 3-d");
        (x.shape.dim(0), x.shape.dim(1), x.shape.dim(2), Shape::d3(x.shape.dim(0), x.shape.dim(2), x.shape.dim(1)))
    };
    let mut out = output(shape, x.device());
    match (&mut out.storage, &x.storage) {
        (Storage::Cpu(o), Storage::Cpu(v)) => cpu::transpose_batched(o, v, batch, r, c),
        (Storage::Cuda(o), Storage::Cuda(v)) => cuda::transpose_batched(o.ptr, v.ptr, batch, r, c),
        _ => panic!("transpose: mixed devices"),
    }
    out
}

/// Permutes the dimensions of a 4-d tensor: output dimension j is input dimension perm[j].
pub fn permute4(x: &Tensor, perm: [usize; 4]) -> Tensor {
    assert!(x.shape.ndim() == 4, "permute4: x must be 4-d");
    let dims = [x.shape.dim(0), x.shape.dim(1), x.shape.dim(2), x.shape.dim(3)];
    let mut seen = [false; 4];
    for &p in perm.iter() {
        assert!(p < 4 && !seen[p], "permute4: bad permutation");
        seen[p] = true;
    }
    let shape = Shape::d4(dims[perm[0]], dims[perm[1]], dims[perm[2]], dims[perm[3]]);
    let mut out = output(shape, x.device());
    match (&mut out.storage, &x.storage) {
        (Storage::Cpu(o), Storage::Cpu(v)) => cpu::permute4(o, v, dims, perm),
        (Storage::Cuda(o), Storage::Cuda(v)) => cuda::permute4(o.ptr, v.ptr, dims, perm),
        _ => panic!("permute4: mixed devices"),
    }
    out
}

/// The inverse permutation, for backward passes.
pub fn inverse_perm(perm: [usize; 4]) -> [usize; 4] {
    let mut inverse = [0usize; 4];
    for j in 0..4 {
        inverse[perm[j]] = j;
    }
    inverse
}

/// out[i, :] = table[idx[i], :]; table is [vocab, cols].
pub fn gather_rows(table: &Tensor, idx: &Indices) -> Tensor {
    assert!(table.shape.ndim() == 2, "gather_rows: the table must be 2-d");
    assert!(table.device() == idx.device(), "gather_rows: the indices are on another device");
    let cols = table.shape.dim(1);
    let vocab = table.shape.dim(0);
    for &i in idx.values() {
        assert!(i >= 0 && (i as usize) < vocab, "gather_rows: index {} out of range", i);
    }
    let mut out = output(Shape::d2(idx.len(), cols), table.device());
    match (&mut out.storage, &table.storage) {
        (Storage::Cpu(o), Storage::Cpu(t)) => cpu::gather_rows(o, t, idx.values(), cols),
        (Storage::Cuda(o), Storage::Cuda(t)) => cuda::gather_rows(o.ptr, t.ptr, idx.dev_ptr(), idx.len(), cols),
        _ => panic!("gather_rows: mixed devices"),
    }
    out
}

/// dtable[idx[i], :] += dout[i, :], in place.
pub fn scatter_add_rows_(dtable: &mut Tensor, dout: &Tensor, idx: &Indices) {
    same_device(dtable, dout, "scatter_add_rows_");
    assert!(dtable.shape.ndim() == 2, "scatter_add_rows_: the table must be 2-d");
    assert!(dtable.device() == idx.device(), "scatter_add_rows_: the indices are on another device");
    let vocab = dtable.shape.dim(0);
    for &i in idx.values() {
        assert!(i >= 0 && (i as usize) < vocab, "scatter_add_rows_: index {} out of range", i);
    }
    let cols = dtable.shape.dim(1);
    assert!(dout.numel() == idx.len() * cols, "scatter_add_rows_: sizes differ");
    match (&mut dtable.storage, &dout.storage) {
        (Storage::Cpu(t), Storage::Cpu(d)) => cpu::scatter_add_rows(t, d, idx.values(), cols),
        (Storage::Cuda(t), Storage::Cuda(d)) => cuda::scatter_add_rows(t.ptr, d.ptr, idx.dev_ptr(), idx.len(), cols),
        _ => panic!("scatter_add_rows_: mixed devices"),
    }
}

/// One Adam step in place on `p`, with moments `m` and `v`.
pub fn adam_(p: &mut Tensor, g: &Tensor, m: &mut Tensor, v: &mut Tensor, lr: f32, b1: f32, b2: f32, eps: f32, wd: f32, c1: f32, c2: f32) {
    assert!(p.numel() == g.numel() && m.numel() == g.numel() && v.numel() == g.numel(), "adam_: sizes differ");
    let n = p.numel();
    match (&mut p.storage, &g.storage, &mut m.storage, &mut v.storage) {
        (Storage::Cpu(pv), Storage::Cpu(gv), Storage::Cpu(mv), Storage::Cpu(vv)) => cpu::adam(pv, gv, mv, vv, lr, b1, b2, eps, wd, c1, c2),
        (Storage::Cuda(pv), Storage::Cuda(gv), Storage::Cuda(mv), Storage::Cuda(vv)) => {
            cuda::adam(pv.ptr, gv.ptr, mv.ptr, vv.ptr, n, lr, b1, b2, eps, wd, c1, c2)
        }
        _ => panic!("adam_: mixed devices"),
    }
}

/// Images [batch, channels, h, w] to patches [batch, (h/p)*(w/p), channels*p*p].
pub fn patchify(img: &Tensor, p: usize) -> Tensor {
    assert!(img.shape.ndim() == 4, "patchify: images must be [batch, channels, h, w]");
    let batch = img.shape.dim(0);
    let channels = img.shape.dim(1);
    let h = img.shape.dim(2);
    let w = img.shape.dim(3);
    assert!(h % p == 0 && w % p == 0, "patchify: the image isn't a multiple of the patch size");
    let mut out = output(Shape::d3(batch, (h / p) * (w / p), channels * p * p), img.device());
    match (&mut out.storage, &img.storage) {
        (Storage::Cpu(o), Storage::Cpu(v)) => cpu::patchify(o, v, batch, channels, h, w, p),
        (Storage::Cuda(o), Storage::Cuda(v)) => cuda::patchify(o.ptr, v.ptr, batch, channels, h, w, p),
        _ => panic!("patchify: mixed devices"),
    }
    out
}

/// Patches back to images of the given size.
pub fn unpatchify(patches: &Tensor, channels: usize, h: usize, w: usize, p: usize) -> Tensor {
    assert!(patches.shape.ndim() == 3, "unpatchify: patches must be 3-d");
    let batch = patches.shape.dim(0);
    assert!(patches.shape.dim(1) == (h / p) * (w / p) && patches.shape.dim(2) == channels * p * p, "unpatchify: shape mismatch");
    let mut out = output(Shape::d4(batch, channels, h, w), patches.device());
    match (&mut out.storage, &patches.storage) {
        (Storage::Cpu(o), Storage::Cpu(v)) => cpu::unpatchify(o, v, batch, channels, h, w, p),
        (Storage::Cuda(o), Storage::Cuda(v)) => cuda::unpatchify(o.ptr, v.ptr, batch, channels, h, w, p),
        _ => panic!("unpatchify: mixed devices"),
    }
    out
}
