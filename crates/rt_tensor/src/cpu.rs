//! CPU kernels over row-major f32 slices. Elementwise work uses 8 lanes of SIMD; matrix products also
//! split their rows across threads with fork-join. These are the reference for the CUDA kernels, and
//! every function here has the same meaning as the shim function of the same name.

use std::simd::prelude::*;
use std::simd::StdFloat;
use std::thread;

use crate::ops::{BinOp, ReduceOp, UnOp};

const LANES: usize = 8;
type F8 = f32x8;

/// Matrix products smaller than this many multiply-adds stay on one thread.
const PARALLEL_WORK: usize = 1 << 18;

/// The threads that kernels may use: the machine's parallelism, at most 32.
pub fn threads() -> usize {
    let count = match thread::available_parallelism() {
        Ok(n) => n.get(),
        Err(_) => 1,
    };
    if count > 32 { 32 } else if count == 0 { 1 } else { count }
}

pub fn fill(x: &mut [f32], value: f32) {
    x.fill(value);
}

// ---------------------------------------------------------------- elementwise

#[inline(always)]
fn bin_scalar(op: BinOp, a: f32, b: f32) -> f32 {
    match op {
        BinOp::Add => a + b,
        BinOp::Sub => a - b,
        BinOp::Mul => a * b,
        BinOp::Div => a / b,
    }
}

#[inline(always)]
fn bin_simd(op: BinOp, a: F8, b: F8) -> F8 {
    match op {
        BinOp::Add => a + b,
        BinOp::Sub => a - b,
        BinOp::Mul => a * b,
        BinOp::Div => a / b,
    }
}

/// out[i] = a[i] op b[i]
pub fn binary(op: BinOp, out: &mut [f32], a: &[f32], b: &[f32]) {
    let n = out.len();
    assert!(a.len() == n && b.len() == n, "binary: lengths differ");
    let mut i = 0;
    while i + LANES <= n {
        let r = bin_simd(op, F8::from_slice(&a[i..]), F8::from_slice(&b[i..]));
        r.copy_to_slice(&mut out[i..]);
        i += LANES;
    }
    while i < n {
        out[i] = bin_scalar(op, a[i], b[i]);
        i += 1;
    }
}

/// out[i] = a[i] op scalar
pub fn binary_scalar(op: BinOp, out: &mut [f32], a: &[f32], scalar: f32) {
    let n = out.len();
    assert!(a.len() == n, "binary_scalar: lengths differ");
    let s = F8::splat(scalar);
    let mut i = 0;
    while i + LANES <= n {
        let r = bin_simd(op, F8::from_slice(&a[i..]), s);
        r.copy_to_slice(&mut out[i..]);
        i += LANES;
    }
    while i < n {
        out[i] = bin_scalar(op, a[i], scalar);
        i += 1;
    }
}

/// a is [rows, cols], b is [cols]
pub fn binary_bcast_row(op: BinOp, out: &mut [f32], a: &[f32], b: &[f32], rows: usize, cols: usize) {
    assert!(b.len() == cols && a.len() == rows * cols && out.len() == rows * cols, "binary_bcast_row: bad sizes");
    for r in 0..rows {
        let start = r * cols;
        binary(op, &mut out[start..start + cols], &a[start..start + cols], b);
    }
}

/// a is [rows, cols], b is [rows]
pub fn binary_bcast_col(op: BinOp, out: &mut [f32], a: &[f32], b: &[f32], rows: usize, cols: usize) {
    assert!(b.len() == rows && a.len() == rows * cols && out.len() == rows * cols, "binary_bcast_col: bad sizes");
    for r in 0..rows {
        let start = r * cols;
        binary_scalar(op, &mut out[start..start + cols], &a[start..start + cols], b[r]);
    }
}

/// a is [outer, mid, inner], b is [outer, inner]
pub fn binary_bcast_mid(op: BinOp, out: &mut [f32], a: &[f32], b: &[f32], outer: usize, mid: usize, inner: usize) {
    assert!(b.len() == outer * inner && a.len() == outer * mid * inner && out.len() == a.len(), "binary_bcast_mid: bad sizes");
    for o in 0..outer {
        let brow = &b[o * inner..(o + 1) * inner];
        for m in 0..mid {
            let start = (o * mid + m) * inner;
            binary(op, &mut out[start..start + inner], &a[start..start + inner], brow);
        }
    }
}

#[inline(always)]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline(always)]
fn un_scalar(op: UnOp, x: f32, p0: f32, p1: f32) -> f32 {
    match op {
        UnOp::Neg => -x,
        UnOp::Exp => x.exp(),
        UnOp::Log => x.ln(),
        UnOp::Sqrt => x.sqrt(),
        UnOp::Rsqrt => 1.0 / x.sqrt(),
        UnOp::Square => x * x,
        UnOp::Relu => if x > 0.0 { x } else { 0.0 },
        UnOp::Silu => x * sigmoid(x),
        UnOp::Tanh => x.tanh(),
        UnOp::Sin => x.sin(),
        UnOp::Cos => x.cos(),
        UnOp::Scale => x * p0,
        UnOp::AddScalar => x + p0,
        UnOp::Pow => x.powf(p0),
        UnOp::Clamp => x.max(p0).min(p1),
        UnOp::Abs => x.abs(),
        UnOp::Sigmoid => sigmoid(x),
        UnOp::Recip => 1.0 / x,
    }
}

/// The derivative of `op` at `x`.
#[inline(always)]
fn un_deriv(op: UnOp, x: f32, p0: f32, p1: f32) -> f32 {
    match op {
        UnOp::Neg => -1.0,
        UnOp::Exp => x.exp(),
        UnOp::Log => 1.0 / x,
        UnOp::Sqrt => 0.5 / x.sqrt(),
        UnOp::Rsqrt => {
            let r = 1.0 / x.sqrt();
            -0.5 * r * r * r
        }
        UnOp::Square => 2.0 * x,
        UnOp::Relu => if x > 0.0 { 1.0 } else { 0.0 },
        UnOp::Silu => {
            let s = sigmoid(x);
            s * (1.0 + x * (1.0 - s))
        }
        UnOp::Tanh => {
            let t = x.tanh();
            1.0 - t * t
        }
        UnOp::Sin => x.cos(),
        UnOp::Cos => -x.sin(),
        UnOp::Scale => p0,
        UnOp::AddScalar => 1.0,
        UnOp::Pow => p0 * x.powf(p0 - 1.0),
        UnOp::Clamp => if x >= p0 && x <= p1 { 1.0 } else { 0.0 },
        UnOp::Abs => if x > 0.0 { 1.0 } else if x < 0.0 { -1.0 } else { 0.0 },
        UnOp::Sigmoid => {
            let s = sigmoid(x);
            s * (1.0 - s)
        }
        UnOp::Recip => -1.0 / (x * x),
    }
}

/// Whether `op` has a SIMD path below.
fn simd_unary(op: UnOp) -> bool {
    match op {
        UnOp::Neg | UnOp::Square | UnOp::Relu | UnOp::Scale | UnOp::AddScalar | UnOp::Abs => true,
        _ => false,
    }
}

#[inline(always)]
fn un_simd(op: UnOp, x: F8, p0: F8) -> F8 {
    match op {
        UnOp::Neg => -x,
        UnOp::Square => x * x,
        UnOp::Relu => x.simd_max(F8::splat(0.0)),
        UnOp::Scale => x * p0,
        UnOp::AddScalar => x + p0,
        UnOp::Abs => x.abs(),
        _ => x,
    }
}

/// out[i] = f(x[i])
pub fn unary(op: UnOp, out: &mut [f32], x: &[f32], p0: f32, p1: f32) {
    let n = out.len();
    assert!(x.len() == n, "unary: lengths differ");
    let mut i = 0;
    if simd_unary(op) {
        let p0v = F8::splat(p0);
        while i + LANES <= n {
            un_simd(op, F8::from_slice(&x[i..]), p0v).copy_to_slice(&mut out[i..]);
            i += LANES;
        }
    }
    while i < n {
        out[i] = un_scalar(op, x[i], p0, p1);
        i += 1;
    }
}

/// dx[i] = dout[i] * f'(x[i])
pub fn unary_bwd(op: UnOp, dx: &mut [f32], dout: &[f32], x: &[f32], p0: f32, p1: f32) {
    let n = dx.len();
    assert!(x.len() == n && dout.len() == n, "unary_bwd: lengths differ");
    for i in 0..n {
        dx[i] = dout[i] * un_deriv(op, x[i], p0, p1);
    }
}

/// x is [rows, 2 * cols]: out[r, c] = x[r, c] * sigmoid(x[r, cols + c])
pub fn glu(out: &mut [f32], x: &[f32], rows: usize, cols: usize) {
    assert!(x.len() == rows * 2 * cols && out.len() == rows * cols, "glu: bad sizes");
    for r in 0..rows {
        let row = &x[r * 2 * cols..(r + 1) * 2 * cols];
        let orow = &mut out[r * cols..(r + 1) * cols];
        for c in 0..cols {
            orow[c] = row[c] * sigmoid(row[cols + c]);
        }
    }
}

pub fn glu_bwd(dx: &mut [f32], dout: &[f32], x: &[f32], rows: usize, cols: usize) {
    assert!(x.len() == rows * 2 * cols && dout.len() == rows * cols && dx.len() == x.len(), "glu_bwd: bad sizes");
    for r in 0..rows {
        let row = &x[r * 2 * cols..(r + 1) * 2 * cols];
        let drow = &dout[r * cols..(r + 1) * cols];
        let dxrow = &mut dx[r * 2 * cols..(r + 1) * 2 * cols];
        for c in 0..cols {
            let a = row[c];
            let s = sigmoid(row[cols + c]);
            let d = drow[c];
            dxrow[c] = d * s;
            dxrow[cols + c] = d * a * s * (1.0 - s);
        }
    }
}

/// y[i] = a * x[i] + y[i]
pub fn axpy(a: f32, x: &[f32], y: &mut [f32]) {
    let n = y.len();
    assert!(x.len() == n, "axpy: lengths differ");
    let av = F8::splat(a);
    let mut i = 0;
    while i + LANES <= n {
        let r = F8::from_slice(&x[i..]).mul_add(av, F8::from_slice(&y[i..]));
        r.copy_to_slice(&mut y[i..]);
        i += LANES;
    }
    while i < n {
        y[i] = a.mul_add(x[i], y[i]);
        i += 1;
    }
}

/// y[i] += x[i]
fn add_in_place(y: &mut [f32], x: &[f32]) {
    let n = y.len();
    assert!(x.len() == n, "add_in_place: lengths differ");
    let mut i = 0;
    while i + LANES <= n {
        let r = F8::from_slice(&x[i..]) + F8::from_slice(&y[i..]);
        r.copy_to_slice(&mut y[i..]);
        i += LANES;
    }
    while i < n {
        y[i] += x[i];
        i += 1;
    }
}

// ---------------------------------------------------------------- matrix products

/// The transpose of a row-major `rows` x `cols` matrix.
pub fn transpose2d(x: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    assert!(x.len() == rows * cols, "transpose2d: bad size");
    let mut out = vec![0.0f32; rows * cols];
    for r in 0..rows {
        let row = &x[r * cols..(r + 1) * cols];
        for c in 0..cols {
            out[c * rows + r] = row[c];
        }
    }
    out
}

/// Row-major C[m, n] = alpha * op(A)[m, k] * op(B)[k, n] + beta * C. A is [m, k] (or [k, m] when
/// `trans_a`), B is [k, n] (or [n, k] when `trans_b`); all packed.
pub fn gemm(trans_a: bool, trans_b: bool, m: usize, n: usize, k: usize, alpha: f32, a: &[f32], b: &[f32], beta: f32, c: &mut [f32]) {
    assert!(a.len() == m * k && b.len() == k * n && c.len() == m * n, "gemm: bad sizes");
    if m == 0 || n == 0 {
        return;
    }
    // Only a transposed operand is copied; the other is borrowed as it is.
    let a_t: Vec<f32> = if trans_a { transpose2d(a, k, m) } else { Vec::new() };
    let b_t: Vec<f32> = if trans_b { transpose2d(b, n, k) } else { Vec::new() };
    let a_nn: &[f32] = if trans_a { a_t.as_slice() } else { a };
    let b_nn: &[f32] = if trans_b { b_t.as_slice() } else { b };
    let work = m * n * k;
    let threads = if work < PARALLEL_WORK { 1 } else { threads() };
    gemm_nn_rows(c, a_nn, b_nn, n, k, alpha, beta, threads);
}

/// Splits the rows of C in halves across threads, then multiplies serially.
fn gemm_nn_rows(c: &mut [f32], a: &[f32], b: &[f32], n: usize, k: usize, alpha: f32, beta: f32, threads: usize) {
    let rows = c.len() / n;
    if threads <= 1 || rows < 2 || rows * n * k < PARALLEL_WORK {
        gemm_nn_serial(c, a, b, n, k, alpha, beta);
        return;
    }
    let half = rows / 2;
    let (c_top, c_bottom) = c.split_at_mut(half * n);
    let (a_top, a_bottom) = a.split_at(half * k);
    let left = threads / 2;
    let right = threads - left;
    thread::join(
        move || gemm_nn_rows(c_top, a_top, b, n, k, alpha, beta, left),
        move || gemm_nn_rows(c_bottom, a_bottom, b, n, k, alpha, beta, right),
    );
}

/// C[rows, n] = alpha * A[rows, k] * B[k, n] + beta * C, one thread, SIMD over the columns of C.
#[inline(never)]
fn gemm_nn_serial(c: &mut [f32], a: &[f32], b: &[f32], n: usize, k: usize, alpha: f32, beta: f32) {
    let rows = c.len() / n;
    for i in 0..rows {
        let crow = &mut c[i * n..(i + 1) * n];
        if beta == 0.0 {
            crow.fill(0.0);
        } else if beta != 1.0 {
            let bv = F8::splat(beta);
            let mut j = 0;
            while j + LANES <= n {
                (F8::from_slice(&crow[j..]) * bv).copy_to_slice(&mut crow[j..]);
                j += LANES;
            }
            while j < n {
                crow[j] *= beta;
                j += 1;
            }
        }
        let arow = &a[i * k..(i + 1) * k];
        for p in 0..k {
            let aip = alpha * arow[p];
            if aip == 0.0 {
                continue;
            }
            axpy(aip, &b[p * n..(p + 1) * n], crow);
        }
    }
}

/// `batch` products laid out one after another; a stride of 0 reuses one operand for every batch.
pub fn gemm_batched(
    trans_a: bool,
    trans_b: bool,
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    a: &[f32],
    stride_a: usize,
    b: &[f32],
    stride_b: usize,
    beta: f32,
    c: &mut [f32],
    stride_c: usize,
    batch: usize,
) {
    assert!(stride_c >= m * n && c.len() >= batch * stride_c, "gemm_batched: bad C");
    if m == 0 || n == 0 || batch == 0 {
        return;
    }
    let threads = if batch * m * n * k < PARALLEL_WORK { 1 } else { threads() };
    gemm_batched_range(trans_a, trans_b, m, n, k, alpha, a, stride_a, b, stride_b, beta, c, stride_c, 0, batch, threads);
}

fn gemm_batched_range(
    trans_a: bool,
    trans_b: bool,
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    a: &[f32],
    stride_a: usize,
    b: &[f32],
    stride_b: usize,
    beta: f32,
    c: &mut [f32],
    stride_c: usize,
    first: usize,
    count: usize,
    threads: usize,
) {
    if threads > 1 && count >= 2 {
        let half = count / 2;
        let (c_front, c_back) = c.split_at_mut(half * stride_c);
        let left = threads / 2;
        let right = threads - left;
        thread::join(
            move || gemm_batched_range(trans_a, trans_b, m, n, k, alpha, a, stride_a, b, stride_b, beta, c_front, stride_c, first, half, left),
            move || gemm_batched_range(trans_a, trans_b, m, n, k, alpha, a, stride_a, b, stride_b, beta, c_back, stride_c, first + half, count - half, right),
        );
        return;
    }
    for i in 0..count {
        let bi = first + i;
        let a_off = bi * stride_a;
        let b_off = bi * stride_b;
        let c_off = i * stride_c;
        let a_t: Vec<f32> = if trans_a { transpose2d(&a[a_off..a_off + m * k], k, m) } else { Vec::new() };
        let b_t: Vec<f32> = if trans_b { transpose2d(&b[b_off..b_off + k * n], n, k) } else { Vec::new() };
        let a_nn: &[f32] = if trans_a { a_t.as_slice() } else { &a[a_off..a_off + m * k] };
        let b_nn: &[f32] = if trans_b { b_t.as_slice() } else { &b[b_off..b_off + k * n] };
        gemm_nn_serial(&mut c[c_off..c_off + m * n], a_nn, b_nn, n, k, alpha, beta);
    }
}

// ---------------------------------------------------------------- reductions

/// out[r] = reduce over x[r, :]
pub fn reduce_rows(op: ReduceOp, out: &mut [f32], x: &[f32], rows: usize, cols: usize) {
    assert!(x.len() == rows * cols && out.len() == rows, "reduce_rows: bad sizes");
    for r in 0..rows {
        let row = &x[r * cols..(r + 1) * cols];
        out[r] = match op {
            ReduceOp::Sum => sum_all(row),
            ReduceOp::Mean => sum_all(row) / cols as f32,
            ReduceOp::Max => {
                let mut m = f32::NEG_INFINITY;
                for &v in row {
                    if v > m {
                        m = v;
                    }
                }
                m
            }
            ReduceOp::SumSq => {
                let mut s = 0.0f32;
                for &v in row {
                    s += v * v;
                }
                s
            }
        };
    }
}

/// out[c] = sum over r of x[r, c]
pub fn reduce_cols_sum(out: &mut [f32], x: &[f32], rows: usize, cols: usize) {
    assert!(x.len() == rows * cols && out.len() == cols, "reduce_cols_sum: bad sizes");
    out.fill(0.0);
    for r in 0..rows {
        add_in_place(out, &x[r * cols..(r + 1) * cols]);
    }
}

/// x is [outer, mid, inner]: out[o, i] = sum over mid
pub fn reduce_mid_sum(out: &mut [f32], x: &[f32], outer: usize, mid: usize, inner: usize) {
    assert!(x.len() == outer * mid * inner && out.len() == outer * inner, "reduce_mid_sum: bad sizes");
    out.fill(0.0);
    for o in 0..outer {
        let orow = &mut out[o * inner..(o + 1) * inner];
        for m in 0..mid {
            let start = (o * mid + m) * inner;
            add_in_place(orow, &x[start..start + inner]);
        }
    }
}

/// The sum of every value.
pub fn sum_all(x: &[f32]) -> f32 {
    let n = x.len();
    let mut acc = F8::splat(0.0);
    let mut i = 0;
    while i + LANES <= n {
        acc += F8::from_slice(&x[i..]);
        i += LANES;
    }
    let mut total = acc.reduce_sum();
    while i < n {
        total += x[i];
        i += 1;
    }
    total
}

/// out = softmax(x * scale) over each row
pub fn softmax_rows(out: &mut [f32], x: &[f32], rows: usize, cols: usize, scale: f32) {
    assert!(x.len() == rows * cols && out.len() == x.len(), "softmax_rows: bad sizes");
    for r in 0..rows {
        let row = &x[r * cols..(r + 1) * cols];
        let orow = &mut out[r * cols..(r + 1) * cols];
        let mut m = f32::NEG_INFINITY;
        for &v in row {
            let s = v * scale;
            if s > m {
                m = s;
            }
        }
        let mut sum = 0.0f32;
        for c in 0..cols {
            let e = (row[c] * scale - m).exp();
            orow[c] = e;
            sum += e;
        }
        let inv = 1.0 / sum;
        for c in 0..cols {
            orow[c] *= inv;
        }
    }
}

/// dx = scale * y * (dout - sum(dout * y)), per row
pub fn softmax_rows_bwd(dx: &mut [f32], dout: &[f32], y: &[f32], rows: usize, cols: usize, scale: f32) {
    assert!(y.len() == rows * cols && dout.len() == y.len() && dx.len() == y.len(), "softmax_rows_bwd: bad sizes");
    for r in 0..rows {
        let start = r * cols;
        let yrow = &y[start..start + cols];
        let drow = &dout[start..start + cols];
        let mut dot = 0.0f32;
        for c in 0..cols {
            dot += drow[c] * yrow[c];
        }
        let dxrow = &mut dx[start..start + cols];
        for c in 0..cols {
            dxrow[c] = scale * yrow[c] * (drow[c] - dot);
        }
    }
}

/// out = (x - mean) * rstd per row, with the statistics saved for the backward pass.
pub fn layernorm_rows(out: &mut [f32], mean: &mut [f32], rstd: &mut [f32], x: &[f32], rows: usize, cols: usize, eps: f32) {
    assert!(x.len() == rows * cols && out.len() == x.len() && mean.len() == rows && rstd.len() == rows, "layernorm_rows: bad sizes");
    for r in 0..rows {
        let start = r * cols;
        let row = &x[start..start + cols];
        let mu = sum_all(row) / cols as f32;
        let mut var = 0.0f32;
        for &v in row {
            let d = v - mu;
            var += d * d;
        }
        var /= cols as f32;
        let rs = 1.0 / (var + eps).sqrt();
        let orow = &mut out[start..start + cols];
        for c in 0..cols {
            orow[c] = (row[c] - mu) * rs;
        }
        mean[r] = mu;
        rstd[r] = rs;
    }
}

/// dx = rstd * (dout - mean(dout) - xhat * mean(dout * xhat)), per row
pub fn layernorm_rows_bwd(dx: &mut [f32], dout: &[f32], x: &[f32], mean: &[f32], rstd: &[f32], rows: usize, cols: usize) {
    assert!(x.len() == rows * cols && dout.len() == x.len() && dx.len() == x.len(), "layernorm_rows_bwd: bad sizes");
    for r in 0..rows {
        let start = r * cols;
        let row = &x[start..start + cols];
        let drow = &dout[start..start + cols];
        let mu = mean[r];
        let rs = rstd[r];
        let mut s1 = 0.0f32;
        let mut s2 = 0.0f32;
        for c in 0..cols {
            let xhat = (row[c] - mu) * rs;
            s1 += drow[c];
            s2 += drow[c] * xhat;
        }
        let m1 = s1 / cols as f32;
        let m2 = s2 / cols as f32;
        let dxrow = &mut dx[start..start + cols];
        for c in 0..cols {
            let xhat = (row[c] - mu) * rs;
            dxrow[c] = rs * (drow[c] - m1 - xhat * m2);
        }
    }
}

// ---------------------------------------------------------------- layout

/// x is [batch, r, c] -> out is [batch, c, r]
pub fn transpose_batched(out: &mut [f32], x: &[f32], batch: usize, r: usize, c: usize) {
    assert!(x.len() == batch * r * c && out.len() == x.len(), "transpose_batched: bad sizes");
    for b in 0..batch {
        let base = b * r * c;
        for i in 0..r {
            for j in 0..c {
                out[base + j * r + i] = x[base + i * c + j];
            }
        }
    }
}

/// Output dimension j is input dimension perm[j].
pub fn permute4(out: &mut [f32], x: &[f32], dims: [usize; 4], perm: [usize; 4]) {
    let n = dims[0] * dims[1] * dims[2] * dims[3];
    assert!(x.len() == n && out.len() == n, "permute4: bad sizes");
    let in_stride = [dims[1] * dims[2] * dims[3], dims[2] * dims[3], dims[3], 1];
    let odims = [dims[perm[0]], dims[perm[1]], dims[perm[2]], dims[perm[3]]];
    let mut index = 0;
    for o0 in 0..odims[0] {
        for o1 in 0..odims[1] {
            for o2 in 0..odims[2] {
                let base = o0 * in_stride[perm[0]] + o1 * in_stride[perm[1]] + o2 * in_stride[perm[2]];
                let step = in_stride[perm[3]];
                for o3 in 0..odims[3] {
                    out[index] = x[base + o3 * step];
                    index += 1;
                }
            }
        }
    }
}

/// out[i, :] = table[idx[i], :]
pub fn gather_rows(out: &mut [f32], table: &[f32], idx: &[i32], cols: usize) {
    assert!(out.len() == idx.len() * cols, "gather_rows: bad sizes");
    for (i, &row) in idx.iter().enumerate() {
        let row = row as usize;
        out[i * cols..(i + 1) * cols].copy_from_slice(&table[row * cols..(row + 1) * cols]);
    }
}

/// dtable[idx[i], :] += dout[i, :]
pub fn scatter_add_rows(dtable: &mut [f32], dout: &[f32], idx: &[i32], cols: usize) {
    assert!(dout.len() == idx.len() * cols, "scatter_add_rows: bad sizes");
    for (i, &row) in idx.iter().enumerate() {
        let row = row as usize;
        add_in_place(&mut dtable[row * cols..(row + 1) * cols], &dout[i * cols..(i + 1) * cols]);
    }
}

/// Adam with decoupled weight decay; c1 and c2 are the bias corrections 1/(1-b1^t) and 1/(1-b2^t).
pub fn adam(p: &mut [f32], g: &[f32], m: &mut [f32], v: &mut [f32], lr: f32, b1: f32, b2: f32, eps: f32, wd: f32, c1: f32, c2: f32) {
    let n = p.len();
    assert!(g.len() == n && m.len() == n && v.len() == n, "adam: lengths differ");
    for i in 0..n {
        let gi = g[i];
        let mi = b1 * m[i] + (1.0 - b1) * gi;
        let vi = b2 * v[i] + (1.0 - b2) * gi * gi;
        m[i] = mi;
        v[i] = vi;
        let update = (mi * c1) / ((vi * c2).sqrt() + eps);
        p[i] -= lr * (update + wd * p[i]);
    }
}

/// img is [batch, channels, h, w] -> out is [batch, (h/p)*(w/p), channels*p*p]
pub fn patchify(out: &mut [f32], img: &[f32], batch: usize, channels: usize, h: usize, w: usize, p: usize) {
    assert!(h % p == 0 && w % p == 0, "patchify: the image isn't a multiple of the patch size");
    let hp = h / p;
    let wp = w / p;
    let patch_len = channels * p * p;
    assert!(img.len() == batch * channels * h * w && out.len() == img.len(), "patchify: bad sizes");
    for b in 0..batch {
        for c in 0..channels {
            for y in 0..h {
                for x in 0..w {
                    let patch = (y / p) * wp + (x / p);
                    let inner = c * p * p + (y % p) * p + (x % p);
                    out[(b * hp * wp + patch) * patch_len + inner] = img[((b * channels + c) * h + y) * w + x];
                }
            }
        }
    }
}

pub fn unpatchify(out: &mut [f32], patches: &[f32], batch: usize, channels: usize, h: usize, w: usize, p: usize) {
    assert!(h % p == 0 && w % p == 0, "unpatchify: the image isn't a multiple of the patch size");
    let hp = h / p;
    let wp = w / p;
    let patch_len = channels * p * p;
    assert!(out.len() == batch * channels * h * w && patches.len() == out.len(), "unpatchify: bad sizes");
    for b in 0..batch {
        for c in 0..channels {
            for y in 0..h {
                for x in 0..w {
                    let patch = (y / p) * wp + (x / p);
                    let inner = c * p * p + (y % p) * p + (x % p);
                    out[((b * channels + c) * h + y) * w + x] = patches[(b * hp * wp + patch) * patch_len + inner];
                }
            }
        }
    }
}

// ---------------------------------------------------------------- fused losses and attention
// Plain reference loops. The CUDA shim does the same work with strided GEMMs and fused kernels; the
// parity test compares the two.

/// softmax(x * scale) per row with the causal mask built in: x is [batch * cols, cols] and row i of
/// each square block sees only columns 0..=i, the rest become 0.
pub fn softmax_causal(out: &mut [f32], x: &[f32], rows: usize, cols: usize, scale: f32) {
    assert!(x.len() == rows * cols && out.len() == x.len(), "softmax_causal: bad sizes");
    for r in 0..rows {
        let limit = r % cols + 1;
        let row = &x[r * cols..(r + 1) * cols];
        let orow = &mut out[r * cols..(r + 1) * cols];
        let mut m = f32::NEG_INFINITY;
        for c in 0..limit {
            let s = row[c] * scale;
            if s > m {
                m = s;
            }
        }
        let mut sum = 0.0f32;
        for c in 0..cols {
            if c < limit {
                let e = (row[c] * scale - m).exp();
                orow[c] = e;
                sum += e;
            } else {
                orow[c] = 0.0;
            }
        }
        let inv = 1.0 / sum;
        for c in 0..limit {
            orow[c] *= inv;
        }
    }
}

/// The mean cross-entropy of logits [rows, cols] against integer labels; `probs` receives the softmax
/// of every row for the backward pass.
pub fn cross_entropy(probs: &mut [f32], logits: &[f32], labels: &[i32], rows: usize, cols: usize) -> f32 {
    assert!(logits.len() == rows * cols && probs.len() == logits.len() && labels.len() == rows, "cross_entropy: bad sizes");
    softmax_rows(probs, logits, rows, cols, 1.0);
    let mut total = 0.0f32;
    for r in 0..rows {
        let row = &logits[r * cols..(r + 1) * cols];
        let mut m = f32::NEG_INFINITY;
        for &v in row {
            if v > m {
                m = v;
            }
        }
        let mut s = 0.0f32;
        for &v in row {
            s += (v - m).exp();
        }
        total += s.ln() + m - row[labels[r] as usize];
    }
    if rows == 0 { 0.0 } else { total / rows as f32 }
}

/// dx = dout / rows * (probs - onehot(labels))
pub fn cross_entropy_bwd(dx: &mut [f32], probs: &[f32], labels: &[i32], dout: f32, rows: usize, cols: usize) {
    assert!(probs.len() == rows * cols && dx.len() == probs.len() && labels.len() == rows, "cross_entropy_bwd: bad sizes");
    let f = dout / rows as f32;
    for r in 0..rows {
        for c in 0..cols {
            let i = r * cols + c;
            let target = if c == labels[r] as usize { 1.0 } else { 0.0 };
            dx[i] = f * (probs[i] - target);
        }
    }
}

/// Multi-head attention over a fused projection qkv [b, t, 3 * d] (query, key and value of each token
/// side by side) into out [b, t, d]; weights [b * h, t, t] receives the softmax for the backward pass.
pub fn attention_fwd(out: &mut [f32], weights: &mut [f32], qkv: &[f32], b: usize, t: usize, d: usize, h: usize, scale: f32, causal: bool) {
    assert!(qkv.len() == b * t * 3 * d && out.len() == b * t * d && weights.len() == b * h * t * t, "attention_fwd: bad sizes");
    let dh = d / h;
    let width = 3 * d;
    for bi in 0..b {
        for hi in 0..h {
            let wbase = (bi * h + hi) * t * t;
            for i in 0..t {
                let qi = (bi * t + i) * width + hi * dh;
                let limit = if causal { i + 1 } else { t };
                let mut m = f32::NEG_INFINITY;
                for j in 0..limit {
                    let kj = (bi * t + j) * width + d + hi * dh;
                    let mut s = 0.0f32;
                    for e in 0..dh {
                        s += qkv[qi + e] * qkv[kj + e];
                    }
                    s *= scale;
                    weights[wbase + i * t + j] = s;
                    if s > m {
                        m = s;
                    }
                }
                let mut sum = 0.0f32;
                for j in 0..t {
                    if j < limit {
                        let e = (weights[wbase + i * t + j] - m).exp();
                        weights[wbase + i * t + j] = e;
                        sum += e;
                    } else {
                        weights[wbase + i * t + j] = 0.0;
                    }
                }
                let inv = 1.0 / sum;
                for j in 0..limit {
                    weights[wbase + i * t + j] *= inv;
                }
                let oi = (bi * t + i) * d + hi * dh;
                for e in 0..dh {
                    out[oi + e] = 0.0;
                }
                for j in 0..limit {
                    let wij = weights[wbase + i * t + j];
                    let vj = (bi * t + j) * width + 2 * d + hi * dh;
                    for e in 0..dh {
                        out[oi + e] += wij * qkv[vj + e];
                    }
                }
            }
        }
    }
}

/// The gradient of `attention_fwd` with respect to qkv, given the gradient of its output.
pub fn attention_bwd(dqkv: &mut [f32], dout: &[f32], weights: &[f32], qkv: &[f32], b: usize, t: usize, d: usize, h: usize, scale: f32) {
    assert!(qkv.len() == b * t * 3 * d && dqkv.len() == qkv.len() && dout.len() == b * t * d && weights.len() == b * h * t * t, "attention_bwd: bad sizes");
    let dh = d / h;
    let width = 3 * d;
    fill(dqkv, 0.0);
    let mut dw = vec![0.0f32; t];
    for bi in 0..b {
        for hi in 0..h {
            let wbase = (bi * h + hi) * t * t;
            for i in 0..t {
                let yi = (bi * t + i) * d + hi * dh;
                // d weights[i, j] = dout_i . v_j, and v_j collects weights[i, j] * dout_i.
                let mut dot = 0.0f32;
                for j in 0..t {
                    let wij = weights[wbase + i * t + j];
                    let vj = (bi * t + j) * width + 2 * d + hi * dh;
                    let mut s = 0.0f32;
                    for e in 0..dh {
                        s += dout[yi + e] * qkv[vj + e];
                        dqkv[vj + e] += wij * dout[yi + e];
                    }
                    dw[j] = s;
                    dot += s * wij;
                }
                // d scores[i, j] = scale * weights[i, j] * (d weights[i, j] - dot); then dq_i and dk_j.
                let qi = (bi * t + i) * width + hi * dh;
                for j in 0..t {
                    let ds = scale * weights[wbase + i * t + j] * (dw[j] - dot);
                    if ds == 0.0 {
                        continue;
                    }
                    let kj = (bi * t + j) * width + d + hi * dh;
                    for e in 0..dh {
                        dqkv[qi + e] += ds * qkv[kj + e];
                        dqkv[kj + e] += ds * qkv[qi + e];
                    }
                }
            }
        }
    }
}

/// adaLN modulation: out[b, t, d] = x[b, t, d] * (base + cond[b, scale_at + d]) + cond[b, shift_at + d] for
/// x [b, t, d] and a condition matrix cond [b, c]; a negative `shift_at` means no shift.
pub fn modulate(out: &mut [f32], x: &[f32], cond: &[f32], b: usize, t: usize, d: usize, c: usize, scale_at: usize, shift_at: i64, base: f32) {
    assert!(x.len() == b * t * d && out.len() == x.len() && cond.len() == b * c, "modulate: bad sizes");
    for bi in 0..b {
        let row = &cond[bi * c..(bi + 1) * c];
        for ti in 0..t {
            let base_index = (bi * t + ti) * d;
            for di in 0..d {
                let s = base + row[scale_at + di];
                let shift = if shift_at >= 0 { row[shift_at as usize + di] } else { 0.0 };
                out[base_index + di] = x[base_index + di] * s + shift;
            }
        }
    }
}

/// The gradient of `modulate` for the condition matrix, as a full [b, c] matrix: token sums of
/// dout * x in the scale window, of dout in the shift window, zero elsewhere.
pub fn modulate_bwd_cond(dcond: &mut [f32], dout: &[f32], x: &[f32], b: usize, t: usize, d: usize, c: usize, scale_at: usize, shift_at: i64) {
    assert!(x.len() == b * t * d && dout.len() == x.len() && dcond.len() == b * c, "modulate_bwd_cond: bad sizes");
    fill(dcond, 0.0);
    for bi in 0..b {
        for ti in 0..t {
            let base_index = (bi * t + ti) * d;
            for di in 0..d {
                let g = dout[base_index + di];
                dcond[bi * c + scale_at + di] += g * x[base_index + di];
                if shift_at >= 0 {
                    dcond[bi * c + shift_at as usize + di] += g;
                }
            }
        }
    }
}
