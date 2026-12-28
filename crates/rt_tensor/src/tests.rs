use super::*;
use crate::ops;

fn close(a: &[f32], b: &[f32], tol: f32) -> bool {
    if a.len() != b.len() {
        return false;
    }
    for i in 0..a.len() {
        let scale = 1.0 + b[i].abs();
        if !((a[i] - b[i]).abs() <= tol * scale) {
            eprintln!("mismatch at {}: {} vs {}", i, a[i], b[i]);
            return false;
        }
    }
    true
}

fn random(shape: Shape, seed: u64) -> Tensor {
    let mut rng = Rng::new(seed);
    Tensor::rand_uniform(shape, -1.0, 1.0, &mut rng, Device::Cpu)
}

fn naive_matmul(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut s = 0.0f32;
            for p in 0..k {
                s += a[i * k + p] * b[p * n + j];
            }
            out[i * n + j] = s;
        }
    }
    out
}

#[test]
fn shapes_count_elements() {
    let s = Shape::d3(2, 3, 4);
    assert_eq!(s.numel(), 24);
    assert_eq!(s.rows(), 6);
    assert_eq!(s.cols(), 4);
    assert_eq!(s.text(), "[2, 3, 4]");
    assert!(Shape::new(&[2, 3]).same(&Shape::d2(2, 3)));
    assert!(!Shape::d2(2, 3).same(&Shape::d2(3, 2)));
    assert!(!Shape::d2(2, 3).same(&Shape::d3(2, 3, 1)));
}

/// The checks that return a `bool` are proved in both directions; here are both answers at run time.
#[test]
fn checks_answer_yes_and_no() {
    let none: [i32; 0] = [];
    assert!(crate::cpu::rows_in_range(&[5, 0, 2, 2], 6));
    assert!(crate::cpu::rows_in_range(&none, 0));
    assert!(!crate::cpu::rows_in_range(&[5, 0, 6], 6));
    assert!(!crate::cpu::rows_in_range(&[0, -1], 6));
    assert!(crate::window_fits(None, 4, 2));
    assert!(crate::window_fits(Some(2), 4, 6));
    assert!(!crate::window_fits(Some(3), 4, 6));
    assert!(!crate::window_fits(Some(7), 0, 6));
    assert!(!crate::window_fits(Some(usize::MAX), 1, 6));
}

#[test]
fn rng_is_deterministic_and_roughly_normal() {
    let mut a = Rng::new(7);
    let mut b = Rng::new(7);
    assert_eq!(a.next_u64(), b.next_u64());
    let mut values = vec![0.0f32; 20000];
    a.fill_normal(&mut values, 0.0, 1.0);
    let mean: f32 = values.iter().sum::<f32>() / values.len() as f32;
    let var: f32 = values.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / values.len() as f32;
    assert!(mean.abs() < 0.05, "mean {}", mean);
    assert!((var - 1.0).abs() < 0.08, "variance {}", var);
    let u = a.uniform();
    assert!(u >= 0.0 && u < 1.0);
}

#[test]
fn elementwise_cpu_matches_scalar_math() {
    let a = random(Shape::d2(7, 13), 1);
    let b = random(Shape::d2(7, 13), 2);
    let sum = ops::add(&a, &b).to_vec();
    let product = ops::mul(&a, &b).to_vec();
    let av = a.to_vec();
    let bv = b.to_vec();
    for i in 0..av.len() {
        assert!((sum[i] - (av[i] + bv[i])).abs() < 1e-6);
        assert!((product[i] - av[i] * bv[i]).abs() < 1e-6);
    }
    let relu = ops::relu(&a).to_vec();
    let silu = ops::silu(&a).to_vec();
    for i in 0..av.len() {
        assert!(relu[i] == if av[i] > 0.0 { av[i] } else { 0.0 });
        let s = av[i] / (1.0 + (-av[i]).exp());
        assert!((silu[i] - s).abs() < 1e-6);
    }
    // Broadcasts.
    let row = random(Shape::d1(13), 3);
    let plus_row = ops::binary_bcast_row(BinOp::Add, &a, &row).to_vec();
    let rv = row.to_vec();
    for i in 0..av.len() {
        assert!((plus_row[i] - (av[i] + rv[i % 13])).abs() < 1e-6);
    }
    let col = random(Shape::d1(7), 4);
    let times_col = ops::binary_bcast_col(BinOp::Mul, &a, &col).to_vec();
    let cv = col.to_vec();
    for i in 0..av.len() {
        assert!((times_col[i] - av[i] * cv[i / 13]).abs() < 1e-6);
    }
    let a3 = random(Shape::d3(2, 5, 6), 5);
    let b2 = random(Shape::d2(2, 6), 6);
    let mid = ops::binary_bcast_mid(BinOp::Sub, &a3, &b2).to_vec();
    let a3v = a3.to_vec();
    let b2v = b2.to_vec();
    for i in 0..a3v.len() {
        let o = i / 30;
        let inner = i % 6;
        assert!((mid[i] - (a3v[i] - b2v[o * 6 + inner])).abs() < 1e-6);
    }
}

#[test]
fn unary_derivatives_match_finite_differences() {
    let x = {
        let mut rng = Rng::new(11);
        Tensor::rand_uniform(Shape::d1(64), 0.3, 2.0, &mut rng, Device::Cpu)
    };
    let ones = Tensor::full(Shape::d1(64), 1.0, Device::Cpu);
    let ops_to_check = [
        UnOp::Neg,
        UnOp::Exp,
        UnOp::Log,
        UnOp::Sqrt,
        UnOp::Rsqrt,
        UnOp::Square,
        UnOp::Relu,
        UnOp::Silu,
        UnOp::Tanh,
        UnOp::Sin,
        UnOp::Cos,
        UnOp::Scale,
        UnOp::AddScalar,
        UnOp::Pow,
        UnOp::Abs,
        UnOp::Sigmoid,
        UnOp::Recip,
    ];
    let eps = 1e-3f32;
    for &op in ops_to_check.iter() {
        let analytic = ops::unary_bwd(op, &ones, &x, 1.7, 3.0).to_vec();
        let plus = ops::unary(op, &ops::add_scalar(&x, eps), 1.7, 3.0).to_vec();
        let minus = ops::unary(op, &ops::add_scalar(&x, -eps), 1.7, 3.0).to_vec();
        for i in 0..64 {
            let numeric = (plus[i] - minus[i]) / (2.0 * eps);
            assert!((analytic[i] - numeric).abs() <= 2e-2 * (1.0 + numeric.abs()), "{:?} at {}: {} vs {}", op, i, analytic[i], numeric);
        }
    }
}

#[test]
fn matmul_cpu_matches_naive_in_every_transposition() {
    let (m, k, n) = (37, 53, 29);
    let a = random(Shape::d2(m, k), 21);
    let b = random(Shape::d2(k, n), 22);
    let want = naive_matmul(a.cpu_data(), b.cpu_data(), m, k, n);
    assert!(close(&ops::matmul(&a, &b, false, false).to_vec(), &want, 1e-4));
    let at = ops::transpose(&a);
    let bt = ops::transpose(&b);
    assert!(close(&ops::matmul(&at, &b, true, false).to_vec(), &want, 1e-4));
    assert!(close(&ops::matmul(&a, &bt, false, true).to_vec(), &want, 1e-4));
    assert!(close(&ops::matmul(&at, &bt, true, true).to_vec(), &want, 1e-4));
    // Large enough to use several threads.
    let big_a = random(Shape::d2(300, 200), 23);
    let big_b = random(Shape::d2(200, 100), 24);
    let want = naive_matmul(big_a.cpu_data(), big_b.cpu_data(), 300, 200, 100);
    assert!(close(&ops::matmul(&big_a, &big_b, false, false).to_vec(), &want, 1e-4));
}

#[test]
fn batched_matmul_broadcasts_a_shared_matrix() {
    let a = random(Shape::d3(4, 6, 5), 31);
    let b3 = random(Shape::d3(4, 5, 7), 32);
    let b2 = random(Shape::d2(5, 7), 33);
    let out3 = ops::matmul_batched(&a, &b3, false, false).to_vec();
    let out2 = ops::matmul_batched(&a, &b2, false, false).to_vec();
    let av = a.to_vec();
    let b3v = b3.to_vec();
    for batch in 0..4 {
        let want3 = naive_matmul(&av[batch * 30..(batch + 1) * 30], &b3v[batch * 35..(batch + 1) * 35], 6, 5, 7);
        assert!(close(&out3[batch * 42..(batch + 1) * 42], &want3, 1e-4));
        let want2 = naive_matmul(&av[batch * 30..(batch + 1) * 30], b2.cpu_data(), 6, 5, 7);
        assert!(close(&out2[batch * 42..(batch + 1) * 42], &want2, 1e-4));
    }
    // Transposed b: scores = q k^T.
    let q = random(Shape::d3(3, 4, 8), 34);
    let kk = random(Shape::d3(3, 4, 8), 35);
    let scores = ops::matmul_batched(&q, &kk, false, true).to_vec();
    let qv = q.to_vec();
    let kv = kk.to_vec();
    for batch in 0..3 {
        for i in 0..4 {
            for j in 0..4 {
                let mut s = 0.0f32;
                for d in 0..8 {
                    s += qv[batch * 32 + i * 8 + d] * kv[batch * 32 + j * 8 + d];
                }
                assert!((scores[batch * 16 + i * 4 + j] - s).abs() < 1e-4);
            }
        }
    }
}

#[test]
fn reductions_softmax_and_layernorm() {
    let x = random(Shape::d2(5, 12), 41);
    let xv = x.to_vec();
    let sums = ops::sum_rows(&x).to_vec();
    let cols = ops::sum_cols(&x).to_vec();
    for r in 0..5 {
        let mut s = 0.0f32;
        for c in 0..12 {
            s += xv[r * 12 + c];
        }
        assert!((sums[r] - s).abs() < 1e-5);
    }
    for c in 0..12 {
        let mut s = 0.0f32;
        for r in 0..5 {
            s += xv[r * 12 + c];
        }
        assert!((cols[c] - s).abs() < 1e-5);
    }
    assert!((ops::sum_all(&x) - sums.iter().sum::<f32>()).abs() < 1e-4);

    let soft = ops::softmax_rows(&x, 0.5).to_vec();
    for r in 0..5 {
        let mut total = 0.0f32;
        for c in 0..12 {
            assert!(soft[r * 12 + c] > 0.0);
            total += soft[r * 12 + c];
        }
        assert!((total - 1.0).abs() < 1e-5);
    }
    let (y, mean, rstd) = ops::layernorm_rows(&x, 1e-5);
    let yv = y.to_vec();
    for r in 0..5 {
        let mut s = 0.0f32;
        let mut sq = 0.0f32;
        for c in 0..12 {
            s += yv[r * 12 + c];
            sq += yv[r * 12 + c] * yv[r * 12 + c];
        }
        assert!(s.abs() < 1e-4);
        assert!((sq / 12.0 - 1.0).abs() < 1e-3);
    }
    assert_eq!(mean.numel(), 5);
    assert_eq!(rstd.numel(), 5);
    // Backward passes agree with finite differences through a random projection.
    let dout = random(Shape::d2(5, 12), 42);
    let dx = ops::softmax_rows_bwd(&dout, &ops::softmax_rows(&x, 0.5), 0.5).to_vec();
    let dxl = ops::layernorm_rows_bwd(&dout, &x, &mean, &rstd).to_vec();
    let dv = dout.to_vec();
    let eps = 1e-3f32;
    for &i in [0usize, 7, 23, 59].iter() {
        let mut plus = xv.clone();
        let mut minus = xv.clone();
        plus[i] += eps;
        minus[i] -= eps;
        let tp = Tensor::from_vec(Shape::d2(5, 12), plus);
        let tm = Tensor::from_vec(Shape::d2(5, 12), minus);
        let sp = ops::softmax_rows(&tp, 0.5).to_vec();
        let sm = ops::softmax_rows(&tm, 0.5).to_vec();
        let mut numeric = 0.0f32;
        for j in 0..60 {
            numeric += dv[j] * (sp[j] - sm[j]) / (2.0 * eps);
        }
        assert!((dx[i] - numeric).abs() < 2e-3, "softmax grad at {}: {} vs {}", i, dx[i], numeric);
        let (lp, _, _) = ops::layernorm_rows(&tp, 1e-5);
        let (lm, _, _) = ops::layernorm_rows(&tm, 1e-5);
        let lpv = lp.to_vec();
        let lmv = lm.to_vec();
        let mut numeric = 0.0f32;
        for j in 0..60 {
            numeric += dv[j] * (lpv[j] - lmv[j]) / (2.0 * eps);
        }
        assert!((dxl[i] - numeric).abs() < 5e-3, "layernorm grad at {}: {} vs {}", i, dxl[i], numeric);
    }
}

#[test]
fn layout_ops_round_trip() {
    let x = random(Shape::d4(2, 3, 4, 5), 51);
    let xv = x.to_vec();
    let p = ops::permute4(&x, [0, 2, 1, 3]);
    assert!(p.shape.same(&Shape::d4(2, 4, 3, 5)));
    let pv = p.to_vec();
    for a in 0..2 {
        for b in 0..3 {
            for c in 0..4 {
                for d in 0..5 {
                    assert!(pv[((a * 4 + c) * 3 + b) * 5 + d] == xv[((a * 3 + b) * 4 + c) * 5 + d]);
                }
            }
        }
    }
    let back = ops::permute4(&p, ops::inverse_perm([0, 2, 1, 3]));
    assert!(close(&back.to_vec(), &xv, 0.0));

    let m = random(Shape::d3(3, 4, 6), 52);
    let t = ops::transpose(&m);
    assert!(t.shape.same(&Shape::d3(3, 6, 4)));
    let tt = ops::transpose(&t);
    assert!(close(&tt.to_vec(), &m.to_vec(), 0.0));

    let img = random(Shape::d4(2, 1, 8, 8), 53);
    let patches = ops::patchify(&img, 4);
    assert!(patches.shape.same(&Shape::d3(2, 4, 16)));
    let pv = patches.to_vec();
    let iv = img.to_vec();
    // The second patch of the first image is columns 4..8 of rows 0..4.
    assert!(pv[1 * 16 + 0] == iv[0 * 8 + 4]);
    assert!(pv[1 * 16 + 5] == iv[1 * 8 + 5]);
    let restored = ops::unpatchify(&patches, 1, 8, 8, 4);
    assert!(close(&restored.to_vec(), &iv, 0.0));

    let table = random(Shape::d2(6, 3), 54);
    let idx = Indices::new(vec![5, 0, 2, 2], Device::Cpu);
    let rows = ops::gather_rows(&table, &idx).to_vec();
    let tv = table.to_vec();
    assert!(close(&rows[0..3], &tv[15..18], 0.0));
    assert!(close(&rows[6..9], &tv[6..9], 0.0));
    let mut dtable = Tensor::zeros(Shape::d2(6, 3), Device::Cpu);
    let dout = Tensor::full(Shape::d2(4, 3), 1.0, Device::Cpu);
    ops::scatter_add_rows_(&mut dtable, &dout, &idx);
    let dv = dtable.to_vec();
    assert!(dv[6] == 2.0 && dv[15] == 1.0 && dv[3] == 0.0);
    // The out-of-place form starts from zeros: rows 5, 0 and 2 receive their sums, the others stay zero.
    let src = random(Shape::d2(4, 3), 56);
    let summed = ops::scatter_add_rows(&src, &idx, 6);
    assert!(summed.shape.same(&Shape::d2(6, 3)));
    let sv = summed.to_vec();
    let s = src.to_vec();
    for c in 0..3 {
        assert!(sv[15 + c] == s[c]); // row 5 <- source row 0
        assert!(sv[c] == s[3 + c]); // row 0 <- source row 1
        assert!(close(&[sv[6 + c]], &[s[6 + c] + s[9 + c]], 1e-6)); // row 2 <- source rows 2 and 3
        assert!(sv[3 + c] == 0.0 && sv[9 + c] == 0.0 && sv[12 + c] == 0.0);
    }
}

#[test]
fn adam_moves_parameters_against_the_gradient() {
    let mut p = Tensor::full(Shape::d1(10), 1.0, Device::Cpu);
    let g = Tensor::full(Shape::d1(10), 0.5, Device::Cpu);
    let mut m = Tensor::zeros(Shape::d1(10), Device::Cpu);
    let mut v = Tensor::zeros(Shape::d1(10), Device::Cpu);
    ops::adam_(&mut p, &g, &mut m, &mut v, 0.1, 0.9, 0.999, 1e-8, 0.0, 1.0 / (1.0 - 0.9), 1.0 / (1.0 - 0.999));
    let pv = p.to_vec();
    // With bias correction the first step moves by about lr in the direction of -sign(g).
    assert!((pv[0] - 0.9).abs() < 1e-4, "{}", pv[0]);
}

/// Every operation gives the same values on the GPU as on the CPU. Skipped without a GPU.
#[test]
fn cuda_matches_cpu() {
    if !cuda_available() {
        eprintln!("no CUDA device: skipping");
        return;
    }
    cuda_init(0);
    let a = random(Shape::d2(33, 70), 61);
    let b = random(Shape::d2(33, 70), 62);
    let ga = a.to_device(Device::Cuda);
    let gb = b.to_device(Device::Cuda);
    assert!(close(&ga.to_vec(), &a.to_vec(), 0.0));
    for &op in [BinOp::Add, BinOp::Sub, BinOp::Mul, BinOp::Div].iter() {
        assert!(close(&ops::binary(op, &ga, &gb).to_vec(), &ops::binary(op, &a, &b).to_vec(), 1e-5));
    }
    let row = random(Shape::d1(70), 63);
    let grow = row.to_device(Device::Cuda);
    assert!(close(&ops::binary_bcast_row(BinOp::Mul, &ga, &grow).to_vec(), &ops::binary_bcast_row(BinOp::Mul, &a, &row).to_vec(), 1e-5));
    let col = random(Shape::d1(33), 64);
    let gcol = col.to_device(Device::Cuda);
    assert!(close(&ops::binary_bcast_col(BinOp::Add, &ga, &gcol).to_vec(), &ops::binary_bcast_col(BinOp::Add, &a, &col).to_vec(), 1e-5));
    for &op in [UnOp::Exp, UnOp::Silu, UnOp::Relu, UnOp::Tanh, UnOp::Square, UnOp::Sigmoid].iter() {
        assert!(close(&ops::unary(op, &ga, 0.0, 0.0).to_vec(), &ops::unary(op, &a, 0.0, 0.0).to_vec(), 1e-4));
        assert!(close(&ops::unary_bwd(op, &gb, &ga, 0.0, 0.0).to_vec(), &ops::unary_bwd(op, &b, &a, 0.0, 0.0).to_vec(), 1e-4));
    }
    assert!(close(&ops::glu(&ga).to_vec(), &ops::glu(&a).to_vec(), 1e-5));

    let w = random(Shape::d2(70, 40), 65);
    let gw = w.to_device(Device::Cuda);
    assert!(close(&ops::matmul(&ga, &gw, false, false).to_vec(), &ops::matmul(&a, &w, false, false).to_vec(), 1e-4));
    assert!(close(&ops::matmul(&ga, &gb, false, true).to_vec(), &ops::matmul(&a, &b, false, true).to_vec(), 1e-4));
    let q = random(Shape::d3(5, 9, 16), 66);
    let k = random(Shape::d3(5, 9, 16), 67);
    let gq = q.to_device(Device::Cuda);
    let gk = k.to_device(Device::Cuda);
    assert!(close(&ops::matmul_batched(&gq, &gk, false, true).to_vec(), &ops::matmul_batched(&q, &k, false, true).to_vec(), 1e-4));

    assert!(close(&ops::sum_rows(&ga).to_vec(), &ops::sum_rows(&a).to_vec(), 1e-4));
    assert!(close(&ops::sum_cols(&ga).to_vec(), &ops::sum_cols(&a).to_vec(), 1e-4));
    // Tall inputs exercise the multi-stripe column reduction.
    let tall = random(Shape::d2(5003, 70), 73);
    let gtall = tall.to_device(Device::Cuda);
    assert!(close(&ops::sum_cols(&gtall).to_vec(), &ops::sum_cols(&tall).to_vec(), 1e-3));
    let deep = random(Shape::d3(3, 2001, 37), 74);
    let gdeep = deep.to_device(Device::Cuda);
    assert!(close(&ops::sum_mid(&gdeep).to_vec(), &ops::sum_mid(&deep).to_vec(), 1e-3));
    assert!((ops::sum_all(&ga) - ops::sum_all(&a)).abs() < 1e-3);
    assert!(close(&ops::softmax_rows(&ga, 0.7).to_vec(), &ops::softmax_rows(&a, 0.7).to_vec(), 1e-5));

    // The fused ops: causal softmax, device-side scalars, cross-entropy and attention.
    let sq = random(Shape::d3(6, 9, 9), 68);
    let gsq = sq.to_device(Device::Cuda);
    assert!(close(&ops::softmax_causal(&gsq, 0.5).to_vec(), &ops::softmax_causal(&sq, 0.5).to_vec(), 1e-5));
    assert!(close(&ops::sum_all_dev(&ga, 0.25).to_vec(), &ops::sum_all_dev(&a, 0.25).to_vec(), 1e-3));
    let scalar = Tensor::from_slice(Shape::d1(1), &[3.0], Device::Cpu);
    let gscalar = scalar.to_device(Device::Cuda);
    assert!(close(&ops::fill_from_scalar(Shape::d2(4, 5), &gscalar, 0.5).to_vec(), &ops::fill_from_scalar(Shape::d2(4, 5), &scalar, 0.5).to_vec(), 0.0));
    let logits = random(Shape::d2(7, 11), 69);
    let glogits = logits.to_device(Device::Cuda);
    let labels: Vec<i32> = vec![0, 10, 3, 3, 7, 1, 5];
    let cpu_labels = crate::Indices::new(labels.clone(), Device::Cpu);
    let gpu_labels = crate::Indices::new(labels.clone(), Device::Cuda);
    let (loss, probs) = ops::cross_entropy(&logits, &cpu_labels);
    let (gloss, gprobs) = ops::cross_entropy(&glogits, &gpu_labels);
    assert!(close(&gloss.to_vec(), &loss.to_vec(), 1e-5));
    assert!(close(&gprobs.to_vec(), &probs.to_vec(), 1e-5));
    let dloss = Tensor::from_slice(Shape::d1(1), &[2.0], Device::Cpu);
    let gdloss = dloss.to_device(Device::Cuda);
    assert!(close(&ops::cross_entropy_bwd(&gdloss, &gprobs, &gpu_labels).to_vec(), &ops::cross_entropy_bwd(&dloss, &probs, &cpu_labels).to_vec(), 1e-5));
    let xm = random(Shape::d3(5, 6, 8), 75);
    let gxm = xm.to_device(Device::Cuda);
    let cond = random(Shape::d2(5, 20), 76);
    let gcond = cond.to_device(Device::Cuda);
    assert!(close(&ops::modulate(&gxm, &gcond, 4, 12, 1.0).to_vec(), &ops::modulate(&xm, &cond, 4, 12, 1.0).to_vec(), 1e-5));
    assert!(close(&ops::modulate(&gxm, &gcond, 0, -1, 0.0).to_vec(), &ops::modulate(&xm, &cond, 0, -1, 0.0).to_vec(), 1e-5));
    let dm = random(Shape::d3(5, 6, 8), 77);
    let gdm = dm.to_device(Device::Cuda);
    assert!(close(&ops::modulate_bwd_cond(&gdm, &gxm, Shape::d2(5, 20), 4, 12).to_vec(), &ops::modulate_bwd_cond(&dm, &xm, Shape::d2(5, 20), 4, 12).to_vec(), 1e-4));
    let qkv = random(Shape::d3(3, 7, 24), 70);
    let gqkv = qkv.to_device(Device::Cuda);
    let dy = random(Shape::d3(3, 7, 8), 71);
    let gdy = dy.to_device(Device::Cuda);
    for &causal in [false, true].iter() {
        let (o, w) = ops::attention_fwd(&qkv, 2, 0.5, causal);
        let (go, gw) = ops::attention_fwd(&gqkv, 2, 0.5, causal);
        assert!(close(&go.to_vec(), &o.to_vec(), 1e-4));
        assert!(close(&gw.to_vec(), &w.to_vec(), 1e-5));
        assert!(close(&ops::attention_bwd(&gdy, &gw, &gqkv, 2, 0.5).to_vec(), &ops::attention_bwd(&dy, &w, &qkv, 2, 0.5).to_vec(), 1e-4));
    }
    let (gy, gmean, grstd) = ops::layernorm_rows(&ga, 1e-5);
    let (y, mean, rstd) = ops::layernorm_rows(&a, 1e-5);
    assert!(close(&gy.to_vec(), &y.to_vec(), 1e-4));
    assert!(close(&gmean.to_vec(), &mean.to_vec(), 1e-5));
    assert!(close(&grstd.to_vec(), &rstd.to_vec(), 1e-4));
    assert!(close(&ops::layernorm_rows_bwd(&gb, &ga, &gmean, &grstd).to_vec(), &ops::layernorm_rows_bwd(&b, &a, &mean, &rstd).to_vec(), 1e-4));
    assert!(close(&ops::softmax_rows_bwd(&gb, &gy, 0.7).to_vec(), &ops::softmax_rows_bwd(&b, &y, 0.7).to_vec(), 1e-4));

    let x4 = random(Shape::d4(2, 3, 4, 5), 68);
    let gx4 = x4.to_device(Device::Cuda);
    assert!(close(&ops::permute4(&gx4, [0, 2, 1, 3]).to_vec(), &ops::permute4(&x4, [0, 2, 1, 3]).to_vec(), 0.0));
    assert!(close(&ops::transpose(&ga).to_vec(), &ops::transpose(&a).to_vec(), 0.0));
    let img = random(Shape::d4(2, 1, 8, 8), 69);
    let gimg = img.to_device(Device::Cuda);
    assert!(close(&ops::patchify(&gimg, 4).to_vec(), &ops::patchify(&img, 4).to_vec(), 0.0));
    let idx_cpu = Indices::new(vec![3, 0, 1, 3], Device::Cpu);
    let idx_gpu = Indices::new(vec![3, 0, 1, 3], Device::Cuda);
    let table = random(Shape::d2(4, 7), 70);
    let gtable = table.to_device(Device::Cuda);
    assert!(close(&ops::gather_rows(&gtable, &idx_gpu).to_vec(), &ops::gather_rows(&table, &idx_cpu).to_vec(), 0.0));
    let mut dt = Tensor::zeros(Shape::d2(4, 7), Device::Cpu);
    let mut gdt = Tensor::zeros(Shape::d2(4, 7), Device::Cuda);
    let dout = random(Shape::d2(4, 7), 71);
    ops::scatter_add_rows_(&mut dt, &dout, &idx_cpu);
    ops::scatter_add_rows_(&mut gdt, &dout.to_device(Device::Cuda), &idx_gpu);
    assert!(close(&gdt.to_vec(), &dt.to_vec(), 1e-5));
    let src = random(Shape::d2(4, 7), 72);
    assert!(close(&ops::scatter_add_rows(&src.to_device(Device::Cuda), &idx_gpu, 4).to_vec(), &ops::scatter_add_rows(&src, &idx_cpu, 4).to_vec(), 1e-5));
    cuda_sync();
}

#[test]
fn cross_entropy_matches_the_definition_and_causal_softmax_masks() {
    let logits = Tensor::from_vec(Shape::d2(2, 3), vec![1.0, 2.0, 3.0, 0.5, 0.0, -0.5]);
    let labels = crate::Indices::new(vec![2, 0], Device::Cpu);
    let (loss, probs) = ops::cross_entropy(&logits, &labels);
    let mut want = 0.0f32;
    let p = probs.to_vec();
    for r in 0..2 {
        let row = &logits.to_vec()[r * 3..(r + 1) * 3];
        let m = row.iter().fold(f32::NEG_INFINITY, |m, &v| if v > m { v } else { m });
        let s: f32 = row.iter().map(|&v| (v - m).exp()).sum();
        want += s.ln() + m - row[[2usize, 0usize][r]];
        let row_sum: f32 = p[r * 3..(r + 1) * 3].iter().sum();
        assert!((row_sum - 1.0).abs() < 1e-5);
    }
    assert!((loss.to_vec()[0] - want / 2.0).abs() < 1e-5);
    let dloss = Tensor::from_slice(Shape::d1(1), &[1.0], Device::Cpu);
    let dx = ops::cross_entropy_bwd(&dloss, &probs, &labels).to_vec();
    assert!((dx[2] - (p[2] - 1.0) / 2.0).abs() < 1e-6 && (dx[0] - p[0] / 2.0).abs() < 1e-6);

    let x = random(Shape::d3(2, 4, 4), 72);
    let y = ops::softmax_causal(&x, 1.3).to_vec();
    for r in 0..8 {
        let i = r % 4;
        let mut sum = 0.0f32;
        for c in 0..4 {
            if c > i {
                assert!(y[r * 4 + c] == 0.0, "row {} column {} should be masked", r, c);
            }
            sum += y[r * 4 + c];
        }
        assert!((sum - 1.0).abs() < 1e-5);
    }
}

#[test]
fn tensors_round_trip_through_rtd_files() {
    let t = random(Shape::d3(2, 3, 4), 7);
    let rtd = t.to_rtd();
    assert_eq!(rtd.dims, vec![2usize, 3, 4]);
    let back = Tensor::from_rtd(&rtd, Device::Cpu).unwrap();
    assert!(back.shape.same(&t.shape));
    assert_eq!(back.to_vec(), t.to_vec());
    let path = "/tmp/rt_tensor_io_test.rtd";
    t.save(path).unwrap();
    let loaded = Tensor::load(path, Device::Cpu).unwrap();
    assert!(loaded.shape.same(&t.shape));
    assert_eq!(loaded.to_vec(), t.to_vec());
    // Integer records become f32; a record with five dimensions, or none, is refused.
    let bytes = Tensor::from_rtd(&rt_data::Rtd::from_u8(&[2], vec![3, 250]), Device::Cpu).unwrap();
    assert_eq!(bytes.to_vec(), vec![3.0f32, 250.0]);
    assert!(Tensor::from_rtd(&rt_data::Rtd::from_f32(&[1, 1, 1, 1, 1], &[1.0]), Device::Cpu).is_err());
    let no_dims: Vec<usize> = Vec::new();
    assert!(Tensor::from_rtd(&rt_data::Rtd::from_f32(&no_dims, &[1.0]), Device::Cpu).is_err());
    assert!(Tensor::load("/nonexistent/tensor.rtd", Device::Cpu).is_err());
}
