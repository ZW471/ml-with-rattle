use super::*;
use rt_tensor::{BinOp, Device, Rng, Shape, Tensor, UnOp};

/// Checks the gradient of `build`'s loss with respect to every input by central differences.
fn check_gradients(inputs: Vec<Tensor>, build: &dyn Fn(&mut Graph, &[Var]) -> Var, probes: usize, tol: f32) {
    let mut g = Graph::new(Device::Cpu);
    let mut vars = Vec::new();
    for (i, t) in inputs.iter().enumerate() {
        vars.push(g.param(&format!("x{}", i), t.clone()));
    }
    let loss = build(&mut g, &vars);
    assert_eq!(g.value(loss).numel(), 1, "the loss must have one element");
    g.backward(loss);
    let analytic: Vec<Vec<f32>> = vars.iter().map(|&v| g.grad(v).expect("a parameter has no gradient").to_vec()).collect();
    let mut rng = Rng::new(99);
    let eps = 1e-3f32;
    for (which, &v) in vars.iter().enumerate() {
        let base = inputs[which].to_vec();
        let n = base.len();
        for _ in 0..probes.min(n) {
            let i = rng.below(n);
            let mut plus = base.clone();
            let mut minus = base.clone();
            plus[i] += eps;
            minus[i] -= eps;
            g.reset();
            g.set_value(v, Tensor::from_vec(inputs[which].shape, plus));
            let loss_plus = build(&mut g, &vars);
            let lp = g.value(loss_plus).to_vec()[0];
            g.reset();
            g.set_value(v, Tensor::from_vec(inputs[which].shape, minus));
            let loss_minus = build(&mut g, &vars);
            let lm = g.value(loss_minus).to_vec()[0];
            g.reset();
            g.set_value(v, Tensor::from_vec(inputs[which].shape, base.clone()));
            let numeric = (lp - lm) / (2.0 * eps);
            let a = analytic[which][i];
            assert!((a - numeric).abs() <= tol * (1.0 + numeric.abs()), "input {} element {}: analytic {} vs numeric {}", which, i, a, numeric);
        }
    }
}

fn random(shape: Shape, seed: u64, low: f32, high: f32) -> Tensor {
    let mut rng = Rng::new(seed);
    Tensor::rand_uniform(shape, low, high, &mut rng, Device::Cpu)
}

/// A random fixed projection so that every output element matters.
fn weighted_sum(g: &mut Graph, x: Var, seed: u64) -> Var {
    let shape = g.shape(x);
    let w = g.input(random(shape, seed, -1.0, 1.0));
    let prod = g.mul(x, w);
    g.sum_all(prod)
}

#[test]
fn binary_and_unary_gradients() {
    let a = random(Shape::d2(3, 5), 1, 0.5, 2.0);
    let b = random(Shape::d2(3, 5), 2, 0.5, 2.0);
    for op in [BinOp::Add, BinOp::Sub, BinOp::Mul, BinOp::Div].iter() {
        let op = *op;
        check_gradients(vec![a.clone(), b.clone()], &|g, v| {
            let y = g.binary(op, v[0], v[1]);
            weighted_sum(g, y, 3)
        }, 6, 2e-2);
    }
    for op in [UnOp::Exp, UnOp::Log, UnOp::Sqrt, UnOp::Square, UnOp::Silu, UnOp::Tanh, UnOp::Sigmoid, UnOp::Relu].iter() {
        let op = *op;
        check_gradients(vec![a.clone()], &|g, v| {
            let y = g.unary(op, v[0], 0.0, 0.0);
            weighted_sum(g, y, 4)
        }, 6, 2e-2);
    }
    check_gradients(vec![a.clone()], &|g, v| {
        let y = g.scale(v[0], 2.5);
        let y = g.add_scalar(y, -1.0);
        weighted_sum(g, y, 5)
    }, 4, 2e-2);
}

#[test]
fn broadcast_gradients() {
    let a = random(Shape::d2(4, 6), 11, 0.5, 2.0);
    let row = random(Shape::d1(6), 12, 0.5, 2.0);
    let col = random(Shape::d1(4), 13, 0.5, 2.0);
    for op in [BinOp::Add, BinOp::Sub, BinOp::Mul, BinOp::Div].iter() {
        let op = *op;
        check_gradients(vec![a.clone(), row.clone()], &|g, v| {
            let y = g.bcast_row(op, v[0], v[1]);
            weighted_sum(g, y, 14)
        }, 6, 2e-2);
        check_gradients(vec![a.clone(), col.clone()], &|g, v| {
            let y = g.bcast_col(op, v[0], v[1]);
            weighted_sum(g, y, 15)
        }, 6, 2e-2);
    }
    let a3 = random(Shape::d3(2, 3, 4), 16, 0.5, 2.0);
    let b2 = random(Shape::d2(2, 4), 17, 0.5, 2.0);
    for op in [BinOp::Add, BinOp::Mul, BinOp::Div].iter() {
        let op = *op;
        check_gradients(vec![a3.clone(), b2.clone()], &|g, v| {
            let y = g.bcast_mid(op, v[0], v[1]);
            weighted_sum(g, y, 18)
        }, 6, 2e-2);
    }
}

#[test]
fn matmul_gradients_in_every_transposition() {
    let a = random(Shape::d2(3, 4), 21, -1.0, 1.0);
    let b = random(Shape::d2(4, 5), 22, -1.0, 1.0);
    check_gradients(vec![a.clone(), b.clone()], &|g, v| {
        let y = g.matmul(v[0], v[1], false, false);
        weighted_sum(g, y, 23)
    }, 8, 2e-2);
    let at = random(Shape::d2(4, 3), 24, -1.0, 1.0);
    let bt = random(Shape::d2(5, 4), 25, -1.0, 1.0);
    check_gradients(vec![at.clone(), b.clone()], &|g, v| {
        let y = g.matmul(v[0], v[1], true, false);
        weighted_sum(g, y, 26)
    }, 8, 2e-2);
    check_gradients(vec![a.clone(), bt.clone()], &|g, v| {
        let y = g.matmul(v[0], v[1], false, true);
        weighted_sum(g, y, 27)
    }, 8, 2e-2);
    check_gradients(vec![at.clone(), bt.clone()], &|g, v| {
        let y = g.matmul(v[0], v[1], true, true);
        weighted_sum(g, y, 28)
    }, 8, 2e-2);
    // Batched, with a 3-d and with a shared 2-d right operand.
    let a3 = random(Shape::d3(2, 3, 4), 29, -1.0, 1.0);
    let b3 = random(Shape::d3(2, 5, 4), 30, -1.0, 1.0);
    check_gradients(vec![a3.clone(), b3.clone()], &|g, v| {
        let y = g.matmul_batched(v[0], v[1], false, true);
        weighted_sum(g, y, 31)
    }, 8, 2e-2);
    check_gradients(vec![a3.clone(), b.clone()], &|g, v| {
        let y = g.matmul_batched(v[0], v[1], false, false);
        weighted_sum(g, y, 32)
    }, 8, 2e-2);
    let a3t = random(Shape::d3(2, 4, 3), 33, -1.0, 1.0);
    check_gradients(vec![a3t.clone(), b.clone()], &|g, v| {
        let y = g.matmul_batched(v[0], v[1], true, false);
        weighted_sum(g, y, 34)
    }, 8, 2e-2);
}

#[test]
fn reduction_softmax_layernorm_glu_gradients() {
    let x = random(Shape::d2(3, 8), 41, -1.0, 1.0);
    check_gradients(vec![x.clone()], &|g, v| {
        let s = g.sum_rows(v[0]);
        weighted_sum(g, s, 42)
    }, 6, 2e-2);
    check_gradients(vec![x.clone()], &|g, v| {
        let s = g.sum_cols(v[0]);
        weighted_sum(g, s, 43)
    }, 6, 2e-2);
    let x3 = random(Shape::d3(2, 3, 4), 44, -1.0, 1.0);
    check_gradients(vec![x3.clone()], &|g, v| {
        let s = g.sum_mid(v[0]);
        weighted_sum(g, s, 45)
    }, 6, 2e-2);
    check_gradients(vec![x.clone()], &|g, v| {
        let s = g.softmax(v[0], 0.7);
        weighted_sum(g, s, 46)
    }, 8, 2e-2);
    check_gradients(vec![x.clone()], &|g, v| {
        let s = g.layernorm(v[0], 1e-5);
        weighted_sum(g, s, 47)
    }, 8, 3e-2);
    check_gradients(vec![x.clone()], &|g, v| {
        let s = g.glu(v[0]);
        weighted_sum(g, s, 48)
    }, 8, 2e-2);
    check_gradients(vec![x.clone()], &|g, v| {
        let m = g.mean_all(v[0]);
        g.square(m)
    }, 4, 2e-2);
}

#[test]
fn layout_gradients() {
    let x = random(Shape::d4(2, 3, 2, 4), 51, -1.0, 1.0);
    check_gradients(vec![x.clone()], &|g, v| {
        let p = g.permute4(v[0], [0, 2, 1, 3]);
        let r = g.reshape(p, Shape::d2(4, 12));
        let t = g.transpose(r);
        weighted_sum(g, t, 52)
    }, 8, 2e-2);
    let img = random(Shape::d4(2, 1, 4, 4), 53, -1.0, 1.0);
    check_gradients(vec![img.clone()], &|g, v| {
        let p = g.patchify(v[0], 2);
        let s = g.silu(p);
        let back = g.unpatchify(s, 1, 4, 4, 2);
        weighted_sum(g, back, 54)
    }, 8, 2e-2);
    let table = random(Shape::d2(5, 3), 55, -1.0, 1.0);
    check_gradients(vec![table.clone()], &|g, v| {
        let rows = g.gather(v[0], rt_tensor::Indices::new(vec![4, 0, 4, 2], Device::Cpu));
        weighted_sum(g, rows, 56)
    }, 8, 2e-2);
    let src = random(Shape::d2(4, 3), 57, -1.0, 1.0);
    check_gradients(vec![src.clone()], &|g, v| {
        let summed = g.scatter_add(v[0], rt_tensor::Indices::new(vec![2, 0, 2, 4], Device::Cpu), 5);
        weighted_sum(g, summed, 58)
    }, 8, 2e-2);
}

#[test]
fn scatter_add_is_the_one_hot_product() {
    let mut g = Graph::new(Device::Cpu);
    let src = g.input(random(Shape::d2(4, 3), 59, -1.0, 1.0));
    let idx = vec![2i32, 0, 2, 4];
    let summed = g.scatter_add(src, rt_tensor::Indices::new(idx.clone(), Device::Cpu), 5);
    // The same sum as onehot^T @ src for the [4, 5] one-hot matrix of the indices.
    let mut onehot = vec![0.0f32; 4 * 5];
    for (i, &row) in idx.iter().enumerate() {
        onehot[i * 5 + row as usize] = 1.0;
    }
    let oh = g.input(Tensor::from_vec(Shape::d2(4, 5), onehot));
    let product = g.matmul(oh, src, true, false);
    let a = g.value(summed).to_vec();
    let b = g.value(product).to_vec();
    assert_eq!(a.len(), 15);
    for i in 0..a.len() {
        assert!((a[i] - b[i]).abs() <= 1e-6, "element {}: {} vs {}", i, a[i], b[i]);
    }
    // Rows 1 and 3, which no index names, are zero.
    assert!(a[3] == 0.0 && a[4] == 0.0 && a[5] == 0.0 && a[9] == 0.0 && a[10] == 0.0 && a[11] == 0.0);
}

#[test]
fn attention_and_mlp_gradients_flow_to_every_parameter() {
    let mut rng = Rng::new(61);
    let mut g = Graph::new(Device::Cpu);
    let attention = Attention::new(&mut g, "attention", 8, 2, &mut rng);
    let mlp = GluMlp::new(&mut g, "mlp", 8, 6, &mut rng);
    let norm = LayerNorm::new(&mut g, "norm", 8, true);
    let embedding = Embedding::new(&mut g, "embedding", 4, 8, 0.5, &mut rng);
    let x = g.input(random(Shape::d3(2, 5, 8), 62, -1.0, 1.0));
    let normed = norm.forward(&mut g, x);
    let attended = attention.forward(&mut g, normed);
    let residual = g.add(x, attended);
    let fed = mlp.forward(&mut g, residual);
    let tokens = embedding.forward(&mut g, &[1, 3]);
    let cond = g.reshape(tokens, Shape::d2(2, 8));
    let modulated = g.bcast_mid(BinOp::Mul, fed, cond);
    let loss = weighted_sum(&mut g, modulated, 63);
    g.backward(loss);
    for p in g.params() {
        let grad = g.grad(p).expect("every parameter gets a gradient");
        let values = grad.to_vec();
        assert!(values.iter().any(|v| *v != 0.0), "parameter {:?} has a zero gradient", p);
    }
    assert!(g.parameter_values() > 300);
}

#[test]
fn adam_fits_a_linear_map() {
    let mut rng = Rng::new(71);
    let mut g = Graph::new(Device::Cpu);
    let layer = Linear::new(&mut g, "layer", 3, 2, true, &mut rng);
    let true_w = Tensor::from_vec(Shape::d2(3, 2), vec![1.0, -2.0, 0.5, 0.25, -1.0, 3.0]);
    let mut adam = Adam::new(&g, 0.05, 0.9, 0.999, 1e-8, 0.0);
    let mut first = 0.0f32;
    let mut last = 0.0f32;
    for step in 0..300 {
        let xs = Tensor::rand_uniform(Shape::d2(32, 3), -1.0, 1.0, &mut rng, Device::Cpu);
        let targets = rt_tensor::ops::matmul(&xs, &true_w, false, false);
        let x = g.input(xs);
        let y = g.input(targets);
        let pred = layer.forward(&mut g, x);
        let loss = g.mse(pred, y);
        let value = g.value(loss).to_vec()[0];
        if step == 0 {
            first = value;
        }
        last = value;
        g.backward(loss);
        adam.step(&mut g, 0.05);
        g.reset();
    }
    assert!(last < first * 0.01, "loss went from {} to {}", first, last);
    let w = g.value(layer.w).to_vec();
    assert!((w[0] - 1.0).abs() < 0.1 && (w[5] - 3.0).abs() < 0.1, "weights {:?}", w);
}

#[test]
fn cosine_schedule_warms_up_and_decays() {
    assert!((cosine_schedule(0, 100, 10, 1.0, 0.1) - 0.1).abs() < 1e-6);
    assert!((cosine_schedule(9, 100, 10, 1.0, 0.1) - 1.0).abs() < 1e-6);
    assert!((cosine_schedule(100, 100, 10, 1.0, 0.1) - 0.1).abs() < 1e-5);
    let mid = cosine_schedule(55, 100, 10, 1.0, 0.1);
    assert!(mid > 0.5 && mid < 0.6, "{}", mid);
}

#[test]
fn cross_entropy_and_causal_attention_gradients() {
    let logits = random(Shape::d2(4, 5), 81, -2.0, 2.0);
    check_gradients(vec![logits.clone()], &|g, v| g.cross_entropy(v[0], &[0, 3, 4, 1]), 10, 2e-2);
    // A causal attention must not let token 0 depend on token 2.
    let mut rng = Rng::new(82);
    let mut g = Graph::new(Device::Cpu);
    let attention = Attention::new_causal(&mut g, "attention", 8, 2, &mut rng);
    let x = random(Shape::d3(1, 3, 8), 83, -1.0, 1.0);
    let xin = g.input(x.clone());
    let out = attention.forward(&mut g, xin);
    let out_a = g.value(out).to_vec();
    g.reset();
    let mut changed = x.to_vec();
    for d in 0..8 {
        changed[2 * 8 + d] += 1.0;
    }
    let xin = g.input(Tensor::from_vec(Shape::d3(1, 3, 8), changed));
    let out = attention.forward(&mut g, xin);
    let out_b = g.value(out).to_vec();
    for d in 0..16 {
        assert!((out_a[d] - out_b[d]).abs() < 1e-5, "token {} changed", d / 8);
    }
    assert!((0..8).any(|d| (out_a[16 + d] - out_b[16 + d]).abs() > 1e-4));
}

#[test]
fn checkpoints_round_trip() {
    let mut rng = Rng::new(91);
    let mut g = Graph::new(Device::Cpu);
    let layer = Linear::new(&mut g, "layer", 3, 2, true, &mut rng);
    let before = g.value(layer.w).to_vec();
    let path = String::from("/tmp/rt_nn_checkpoint_test.rtdb");
    crate::checkpoint::save(&g, &path).unwrap();
    g.set_value(layer.w, Tensor::zeros(Shape::d2(3, 2), Device::Cpu));
    crate::checkpoint::load(&mut g, &path).unwrap();
    assert_eq!(g.value(layer.w).to_vec(), before);
    // The file is a bundle of the parameters under their names, with their shapes.
    let bundle = rt_data::Bundle::load(&path).unwrap();
    assert_eq!(bundle.len(), 2);
    assert_eq!(bundle.get("layer.weight").unwrap().dims, vec![3usize, 2]);
    assert_eq!(bundle.get("layer.bias").unwrap().dims, vec![2usize]);
    assert_eq!(bundle.get("layer.weight").unwrap().to_f32(), before);
    assert_eq!(g.param_names(), vec![String::from("layer.weight"), String::from("layer.bias")]);
    // Records are matched by name, whatever their order; an older positional bundle by position.
    let mut reordered = rt_data::Bundle::new();
    reordered.push("layer.bias", rt_data::Rtd::from_f32(&[2], &[5.0, 6.0]));
    reordered.push("layer.weight", rt_data::Rtd::from_f32(&[3, 2], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]));
    crate::checkpoint::from_bundle(&mut g, &reordered).unwrap();
    assert_eq!(g.value(layer.b.unwrap()).to_vec(), vec![5.0f32, 6.0]);
    let mut positional = rt_data::Bundle::new();
    positional.push("param.0", rt_data::Rtd::from_f32(&[3, 2], &before));
    positional.push("param.1", rt_data::Rtd::from_f32(&[2], &[0.0, 0.0]));
    crate::checkpoint::from_bundle(&mut g, &positional).unwrap();
    assert_eq!(g.value(layer.w).to_vec(), before);
    let mut misnamed = rt_data::Bundle::new();
    misnamed.push("other.weight", rt_data::Rtd::from_f32(&[3, 2], &before));
    misnamed.push("layer.bias", rt_data::Rtd::from_f32(&[2], &[0.0, 0.0]));
    assert!(crate::checkpoint::from_bundle(&mut g, &misnamed).is_err());
    // Another architecture is refused: a different parameter count, or the same count with other shapes.
    let mut other = Graph::new(Device::Cpu);
    Linear::new(&mut other, "layer", 4, 2, true, &mut rng);
    assert!(crate::checkpoint::load(&mut other, &path).is_err());
    let mut third = Graph::new(Device::Cpu);
    Linear::new(&mut third, "a", 2, 3, false, &mut rng);
    Linear::new(&mut third, "b", 3, 2, false, &mut rng);
    assert!(crate::checkpoint::load(&mut third, &path).is_err());
    // The older flat format (every value in one 1-d tensor) still loads.
    let flat = String::from("/tmp/rt_nn_checkpoint_test_flat.rtd");
    crate::checkpoint::save_flat(&g, &flat).unwrap();
    g.set_value(layer.w, Tensor::zeros(Shape::d2(3, 2), Device::Cpu));
    crate::checkpoint::load(&mut g, &flat).unwrap();
    assert_eq!(g.value(layer.w).to_vec(), before);
    assert!(crate::checkpoint::load(&mut other, &flat).is_err());
    assert!(crate::checkpoint::load(&mut g, "/nonexistent/model.rtdb").is_err());
    // A refused bundle leaves every parameter as it was, even those whose records were fine.
    let mut mixed = rt_data::Bundle::new();
    mixed.push("layer.weight", rt_data::Rtd::from_f32(&[3, 2], &[0.0; 6]));
    mixed.push("layer.bias", rt_data::Rtd::from_f32(&[3], &[0.0; 3]));
    assert!(crate::checkpoint::from_bundle(&mut g, &mixed).is_err());
    assert_eq!(g.value(layer.w).to_vec(), before);
}

#[test]
fn attention_gradients_match_finite_differences() {
    // [batch 2, tokens 3, 3 * dim 4] with 2 heads, plain and causal.
    let qkv = random(Shape::d3(2, 3, 12), 84, -1.0, 1.0);
    for &causal in [false, true].iter() {
        check_gradients(vec![qkv.clone()], &|g, v| {
            let y = g.attention(v[0], 2, causal);
            weighted_sum(g, y, 85)
        }, 30, 2e-2);
    }
    // The fused op agrees with the same attention spelled out with the basic ops.
    let mut g = Graph::new(Device::Cpu);
    let x = g.input(qkv.clone());
    let fused = g.attention(x, 2, false);
    let fused_values = g.value(fused).to_vec();
    let data = qkv.to_vec();
    let (b, t, d, h) = (2usize, 3usize, 4usize, 2usize);
    let dh = d / h;
    let mut parts: Vec<Vec<f32>> = Vec::new();
    for which in 0..3 {
        let mut part = vec![0.0f32; b * h * t * dh];
        for bi in 0..b {
            for ti in 0..t {
                for hi in 0..h {
                    for e in 0..dh {
                        part[((bi * h + hi) * t + ti) * dh + e] = data[(bi * t + ti) * 3 * d + which * d + hi * dh + e];
                    }
                }
            }
        }
        parts.push(part);
    }
    let q = g.input(Tensor::from_vec(Shape::d3(b * h, t, dh), parts[0].clone()));
    let k = g.input(Tensor::from_vec(Shape::d3(b * h, t, dh), parts[1].clone()));
    let v = g.input(Tensor::from_vec(Shape::d3(b * h, t, dh), parts[2].clone()));
    let scores = g.matmul_batched(q, k, false, true);
    let weights = g.softmax(scores, 1.0 / (dh as f32).sqrt());
    let mixed = g.matmul_batched(weights, v, false, false);
    let mixed_values = g.value(mixed).to_vec();
    for bi in 0..b {
        for ti in 0..t {
            for hi in 0..h {
                for e in 0..dh {
                    let a = fused_values[(bi * t + ti) * d + hi * dh + e];
                    let r = mixed_values[((bi * h + hi) * t + ti) * dh + e];
                    assert!((a - r).abs() < 1e-5, "fused {} vs composed {}", a, r);
                }
            }
        }
    }
}

#[test]
fn backward_frees_intermediates_but_keeps_the_loss() {
    let mut g = Graph::new(Device::Cpu);
    let w = g.param("w", random(Shape::d2(3, 3), 86, -1.0, 1.0));
    let x = g.input(random(Shape::d2(2, 3), 87, -1.0, 1.0));
    let h = g.matmul(x, w, false, false);
    let loss = g.mean_all(h);
    let before = g.value(loss).to_vec()[0];
    g.backward(loss);
    assert!(g.value(loss).to_vec()[0] == before);
    assert!(g.grad(w).is_some());
    assert!(g.value(w).numel() == 9);
    assert!(g.value(x).numel() == 6);
}

#[test]
fn modulate_and_gate_match_the_broadcast_ops_and_their_gradients() {
    let x = random(Shape::d3(2, 3, 4), 88, -1.0, 1.0);
    let cond = random(Shape::d2(2, 12), 89, -1.0, 1.0);
    check_gradients(vec![x.clone(), cond.clone()], &|g, v| {
        let m = g.modulate(v[0], v[1], 0, 4);
        let gated = g.gate(m, v[1], 8);
        weighted_sum(g, gated, 90)
    }, 30, 2e-2);
    // Against the same thing spelled out with reshapes and broadcasts.
    let mut g = Graph::new(Device::Cpu);
    let xv = g.input(x.clone());
    let cv = g.input(cond.clone());
    let fused = g.modulate(xv, cv, 0, 4);
    let fused_values = g.value(fused).to_vec();
    let c = cond.to_vec();
    let mut shift = vec![0.0f32; 8];
    let mut scale = vec![0.0f32; 8];
    for b in 0..2 {
        for d in 0..4 {
            shift[b * 4 + d] = c[b * 12 + d];
            scale[b * 4 + d] = c[b * 12 + 4 + d];
        }
    }
    let shift = g.input(Tensor::from_vec(Shape::d2(2, 4), shift));
    let scale = g.input(Tensor::from_vec(Shape::d2(2, 4), scale));
    let scale1 = g.add_scalar(scale, 1.0);
    let scaled = g.bcast_mid(BinOp::Mul, xv, scale1);
    let reference = g.bcast_mid(BinOp::Add, scaled, shift);
    let reference_values = g.value(reference).to_vec();
    for i in 0..24 {
        assert!((fused_values[i] - reference_values[i]).abs() < 1e-5, "element {}: {} vs {}", i, fused_values[i], reference_values[i]);
    }
}
