//! Builds a small computation graph by hand, runs the backward pass, and checks every gradient against
//! central finite differences, plots the two against each other, and times forward plus backward on
//! the CPU and, if present, on CUDA.
//!
//!     autograd_demo [--iterations 1000] [--out DIR]
//!
//! DIR (default outputs/autograd_demo) receives gradients.png: one point per parameter element, the
//! analytic gradient against its central finite difference, which should all lie on the diagonal.

use std::time::Instant;

use rt_data::Args;
use rt_nn::{Graph, Var};
use rt_plot::{LinePlot, Rgb};
use rt_tensor::{BinOp, Device, Rng, Shape, Tensor};

/// The parameters of the toy network: a linear layer, a LayerNorm scale and a second linear layer.
struct Toy {
    w1: Var,
    b1: Var,
    gamma: Var,
    w2: Var,
}

impl Toy {
    fn new(g: &mut Graph, rng: &mut Rng) -> Toy {
        Toy {
            w1: g.param("w1", Tensor::rand_uniform(Shape::d2(3, 5), -0.8, 0.8, rng, g.device)),
            b1: g.param("b1", Tensor::rand_uniform(Shape::d1(5), -0.3, 0.3, rng, g.device)),
            gamma: g.param("gamma", Tensor::rand_uniform(Shape::d1(5), 0.5, 1.5, rng, g.device)),
            w2: g.param("w2", Tensor::rand_uniform(Shape::d2(5, 4), -0.8, 0.8, rng, g.device)),
        }
    }

    /// loss = mean((softmax(layernorm(silu(x W1 + b1)) * gamma W2) - target)^2)
    fn loss(&self, g: &mut Graph, x: Var, target: Var) -> Var {
        let h = g.matmul(x, self.w1, false, false);
        let h = g.bcast_row(BinOp::Add, h, self.b1);
        let h = g.silu(h);
        let n = g.layernorm(h, 1e-5);
        let n = g.bcast_row(BinOp::Mul, n, self.gamma);
        let logits = g.matmul(n, self.w2, false, false);
        let y = g.softmax(logits, 1.0);
        g.mse(y, target)
    }
}

fn show(name: &str, values: &[f32]) {
    let mut text = String::new();
    for (i, v) in values.iter().enumerate() {
        if i > 0 {
            text.push_str(", ");
        }
        text.push_str(&format!("{:.4}", v));
    }
    println!("  d loss / d {:<5} = [{}]", name, text);
}

fn main() -> u8 {
    let args = Args::from_env();
    let iterations = args.usize("iterations", 1000);
    let out_dir = args.text("out", "outputs/autograd_demo");
    let mut rng = Rng::new(7);
    let x_data = Tensor::rand_uniform(Shape::d2(4, 3), -1.0, 1.0, &mut rng, Device::Cpu);
    let target_data = {
        let mut t = Tensor::rand_uniform(Shape::d2(4, 4), 0.0, 1.0, &mut rng, Device::Cpu);
        // Rows that sum to one, like the softmax output.
        let mut values = t.to_vec();
        for row in 0..4 {
            let mut s = 0.0f32;
            for c in 0..4 {
                s += values[row * 4 + c];
            }
            for c in 0..4 {
                values[row * 4 + c] /= s;
            }
        }
        t = Tensor::from_vec(Shape::d2(4, 4), values);
        t
    };

    // 1. The graph by hand, on the CPU.
    let mut g = Graph::new(Device::Cpu);
    let toy = Toy::new(&mut g, &mut rng);
    let x = g.input(x_data.clone());
    let target = g.input(target_data.clone());
    let loss = toy.loss(&mut g, x, target);
    println!("loss = {:.6}", g.value(loss).to_vec()[0]);
    g.backward(loss);
    let names = ["w1", "b1", "gamma", "w2"];
    let params = [toy.w1, toy.b1, toy.gamma, toy.w2];
    let mut analytic: Vec<Vec<f32>> = Vec::new();
    for (i, &p) in params.iter().enumerate() {
        let grad = g.grad(p).expect("every parameter gets a gradient").to_vec();
        if grad.len() <= 5 {
            show(names[i], &grad);
        } else {
            show(&format!("{}[0..5]", names[i]), &grad[0..5]);
        }
        analytic.push(grad);
    }

    // 2. Every gradient element against central finite differences.
    println!("finite differences (eps = 1e-3):");
    let eps = 1e-3f32;
    let mut worst_rel = 0.0f32;
    let mut numeric_all: Vec<Vec<f32>> = Vec::new();
    for (i, &p) in params.iter().enumerate() {
        let base = g.value(p).to_vec();
        let shape = g.shape(p);
        let mut max_abs = 0.0f32;
        let mut max_rel = 0.0f32;
        let mut numeric_here: Vec<f32> = Vec::with_capacity(base.len());
        for k in 0..base.len() {
            let mut plus = base.clone();
            let mut minus = base.clone();
            plus[k] += eps;
            minus[k] -= eps;
            g.reset();
            g.set_value(p, Tensor::from_vec(shape, plus));
            let (x, target) = (g.input(x_data.clone()), g.input(target_data.clone()));
            let loss_plus = toy.loss(&mut g, x, target);
            let lp = g.value(loss_plus).to_vec()[0];
            g.reset();
            g.set_value(p, Tensor::from_vec(shape, minus));
            let (x, target) = (g.input(x_data.clone()), g.input(target_data.clone()));
            let loss_minus = toy.loss(&mut g, x, target);
            let lm = g.value(loss_minus).to_vec()[0];
            g.reset();
            g.set_value(p, Tensor::from_vec(shape, base.clone()));
            let numeric = (lp - lm) / (2.0 * eps);
            numeric_here.push(numeric);
            let abs = (analytic[i][k] - numeric).abs();
            let rel = abs / (1e-6 + numeric.abs().max(analytic[i][k].abs()));
            max_abs = max_abs.max(abs);
            max_rel = max_rel.max(rel);
        }
        worst_rel = worst_rel.max(max_rel);
        numeric_all.push(numeric_here);
        println!("  {:<5} {:>3} values: max |analytic - numeric| = {:.2e}, max relative = {:.2e}", names[i], base.len(), max_abs, max_rel);
    }
    let ok = worst_rel < 2e-2;
    println!("gradient check {}", if ok { "passed" } else { "FAILED" });

    // The check as a picture: analytic against numeric, one point per element, on the diagonal if right.
    if std::fs::create_dir_all(&out_dir).is_err() {
        eprintln!("cannot create {}", out_dir);
    }
    let mut lo = f32::INFINITY;
    let mut hi = f32::NEG_INFINITY;
    for values in analytic.iter() {
        for &v in values.iter() {
            lo = lo.min(v);
            hi = hi.max(v);
        }
    }
    let margin = 0.05 * (hi - lo).max(1e-6);
    let mut plot = LinePlot::new(900, 600);
    plot.set_title("autograd_demo: gradient check (eps = 1e-3)").set_labels("analytic d loss / d theta", "finite difference");
    plot.add_series(&[lo - margin, hi + margin], &[lo - margin, hi + margin], Rgb::cycle(7), "y = x");
    for i in 0..params.len() {
        plot.add_scatter(&analytic[i], &numeric_all[i], Rgb::cycle(i), names[i]);
    }
    let path = format!("{}/gradients.png", out_dir);
    if plot.render().save(&path).is_err() {
        eprintln!("cannot write {}", path);
    } else {
        println!("wrote {}", path);
    }

    // 3. The same graph on CUDA, compared with the CPU gradients.
    let cuda = rt_tensor::cuda_available();
    if cuda {
        rt_tensor::cuda_init(0);
        let mut gc = Graph::new(Device::Cuda);
        let toy_c = Toy {
            w1: gc.param("w1", g.value(toy.w1).clone()),
            b1: gc.param("b1", g.value(toy.b1).clone()),
            gamma: gc.param("gamma", g.value(toy.gamma).clone()),
            w2: gc.param("w2", g.value(toy.w2).clone()),
        };
        let (x, target) = (gc.input(x_data.clone()), gc.input(target_data.clone()));
        let loss = toy_c.loss(&mut gc, x, target);
        gc.backward(loss);
        let params_c = [toy_c.w1, toy_c.b1, toy_c.gamma, toy_c.w2];
        let mut max_diff = 0.0f32;
        for (i, &p) in params_c.iter().enumerate() {
            let grad = gc.grad(p).expect("gradient").to_vec();
            for k in 0..grad.len() {
                max_diff = max_diff.max((grad[k] - analytic[i][k]).abs());
            }
        }
        println!("CUDA gradients agree with the CPU's to {:.2e}", max_diff);
        gc.reset();
    } else {
        println!("no CUDA device: skipping the device comparison");
    }

    // 4. Timing: forward, backward and reset, many times.
    let mut cpu_seconds = 0.0f64;
    {
        let started = Instant::now();
        for _ in 0..iterations {
            g.reset();
            let (x, target) = (g.input(x_data.clone()), g.input(target_data.clone()));
            let loss = toy.loss(&mut g, x, target);
            g.backward(loss);
        }
        cpu_seconds = started.elapsed().as_secs_f64();
        println!("CPU: {} iterations of forward + backward in {:.3} s ({:.1} us each)", iterations, cpu_seconds, 1e6 * cpu_seconds / iterations as f64);
    }
    let mut cuda_seconds = 0.0f64;
    if cuda {
        let mut gc = Graph::new(Device::Cuda);
        let toy_c = Toy::new(&mut gc, &mut rng);
        let started = Instant::now();
        for _ in 0..iterations {
            gc.reset();
            let (x, target) = (gc.input(x_data.clone()), gc.input(target_data.clone()));
            let loss = toy_c.loss(&mut gc, x, target);
            gc.backward(loss);
        }
        rt_tensor::cuda_sync();
        cuda_seconds = started.elapsed().as_secs_f64();
        println!("CUDA: {} iterations of forward + backward in {:.3} s ({:.1} us each)", iterations, cuda_seconds, 1e6 * cuda_seconds / iterations as f64);
    }
    println!(
        "summary example=autograd_demo device=Cpu seconds={:.3} throughput={:.0} unit=iterations/s peak_mib=0 metric=max_relative_error value={:.2e}",
        cpu_seconds,
        iterations as f64 / cpu_seconds,
        worst_rel
    );
    if cuda {
        println!(
            "summary example=autograd_demo device=Cuda seconds={:.3} throughput={:.0} unit=iterations/s peak_mib={:.3} metric=max_relative_error value={:.2e}",
            cuda_seconds,
            iterations as f64 / cuda_seconds,
            rt_tensor::cuda_bytes_peak() as f64 / 1048576.0,
            worst_rel
        );
    }
    if ok { 0 } else { 1 }
}
