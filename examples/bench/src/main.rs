//! CPU versus CUDA: square matrix products, an attention layer's forward and backward pass, and a full
//! training step of an MLP classifier. Prints a markdown table, writes it to OUT/bench.md, and plots
//! the matmul throughput to OUT/gemm.png.
//!
//!     bench [--out DIR] [--sizes 256,512,1024,2048,4096] [--cpu-max 2048] [--repeats 5] [--no-cuda]

use std::time::Instant;

use rt_data::Args;
use rt_nn::{Adam, Attention, Graph, Linear};
use rt_plot::{LinePlot, Rgb};
use rt_tensor::{ops, Device, Rng, Shape, Tensor};

/// Milliseconds with a precision that keeps three significant digits for small times.
fn fmt_ms(seconds: f64) -> String {
    let ms = seconds * 1e3;
    if ms < 1.0 {
        format!("{:.3} ms", ms)
    } else if ms < 10.0 {
        format!("{:.2} ms", ms)
    } else {
        format!("{:.1} ms", ms)
    }
}

fn sync(device: Device) {
    if device == Device::Cuda {
        rt_tensor::cuda_sync();
    }
}

/// Seconds per matrix product of two n x n matrices, the best of `repeats` after a warm-up.
fn time_gemm(n: usize, device: Device, repeats: usize, rng: &mut Rng) -> f64 {
    let a = Tensor::rand_uniform(Shape::d2(n, n), -1.0, 1.0, rng, device);
    let b = Tensor::rand_uniform(Shape::d2(n, n), -1.0, 1.0, rng, device);
    let warm = ops::matmul(&a, &b, false, false);
    sync(device);
    let mut best = f64::INFINITY;
    let mut keep = warm;
    for _ in 0..repeats {
        let started = Instant::now();
        keep = ops::matmul(&a, &b, false, false);
        sync(device);
        best = best.min(started.elapsed().as_secs_f64());
    }
    let _ = keep.numel();
    best
}

/// Seconds per forward + backward pass of one attention layer over [batch, tokens, dim].
fn time_attention(batch: usize, tokens: usize, dim: usize, heads: usize, device: Device, repeats: usize, rng: &mut Rng) -> f64 {
    let mut g = Graph::new(device);
    let attention = Attention::new(&mut g, "attention", dim, heads, rng);
    let x_data = Tensor::rand_uniform(Shape::d3(batch, tokens, dim), -1.0, 1.0, rng, device);
    let mut best = f64::INFINITY;
    for i in 0..repeats + 1 {
        let started = Instant::now();
        let x = g.input(x_data.clone());
        let y = attention.forward(&mut g, x);
        let loss = g.sum_all(y);
        g.backward(loss);
        sync(device);
        let seconds = started.elapsed().as_secs_f64();
        g.reset();
        if i > 0 {
            best = best.min(seconds);
        }
    }
    best
}

/// Seconds per training step (forward, backward, Adam) of a 784-512-256-10 MLP on a batch.
fn time_mlp_step(batch: usize, device: Device, repeats: usize, rng: &mut Rng) -> f64 {
    let mut g = Graph::new(device);
    let first = Linear::new(&mut g, "first", 784, 512, true, rng);
    let second = Linear::new(&mut g, "second", 512, 256, true, rng);
    let out = Linear::new(&mut g, "out", 256, 10, true, rng);
    let mut adam = Adam::new(&g, 1e-3, 0.9, 0.999, 1e-8, 0.0);
    let x_data = Tensor::rand_uniform(Shape::d2(batch, 784), -1.0, 1.0, rng, device);
    let mut labels: Vec<i32> = Vec::with_capacity(batch);
    for _ in 0..batch {
        labels.push(rng.below(10) as i32);
    }
    let mut best = f64::INFINITY;
    for i in 0..repeats + 1 {
        let started = Instant::now();
        let x = g.input(x_data.clone());
        let h = first.forward(&mut g, x);
        let h = g.relu(h);
        let h = second.forward(&mut g, h);
        let h = g.relu(h);
        let logits = out.forward(&mut g, h);
        let loss = g.cross_entropy(logits, &labels);
        g.backward(loss);
        adam.step(&mut g, 1e-3);
        g.reset();
        sync(device);
        let seconds = started.elapsed().as_secs_f64();
        if i > 0 {
            best = best.min(seconds);
        }
    }
    best
}

fn main() -> u8 {
    let args = Args::from_env();
    let out_dir = args.text("out", "outputs/bench");
    let sizes_text = args.text("sizes", "256,512,1024,2048,4096");
    let cpu_max = args.usize("cpu-max", 2048);
    let repeats = args.usize("repeats", 5);
    let use_cuda = !args.flag("no-cuda") && rt_tensor::cuda_available();
    if use_cuda {
        rt_tensor::cuda_init(0);
    }
    if std::fs::create_dir_all(&out_dir).is_err() {
        eprintln!("can't create {}", out_dir);
        return 1;
    }
    let mut sizes: Vec<usize> = Vec::new();
    for word in sizes_text.split(',') {
        match word.trim().parse::<usize>() {
            Ok(n) => sizes.push(n),
            Err(_) => {
                eprintln!("--sizes needs numbers separated by commas");
                return 2;
            }
        }
    }
    let mut rng = Rng::new(3);
    let mut table = String::new();
    table.push_str(&format!("CPU threads: {}; CUDA: {}\n\n", rt_tensor::cpu_threads(), if use_cuda { "yes" } else { "no" }));
    table.push_str("| Benchmark | CPU | CUDA |\n|---|---|---|\n");

    let mut cpu_xs: Vec<f32> = Vec::new();
    let mut cpu_ys: Vec<f32> = Vec::new();
    let mut cuda_xs: Vec<f32> = Vec::new();
    let mut cuda_ys: Vec<f32> = Vec::new();
    for &n in sizes.iter() {
        let flops = 2.0 * (n as f64) * (n as f64) * (n as f64);
        let cpu_text = if n <= cpu_max {
            let seconds = time_gemm(n, Device::Cpu, if n >= 2048 { 2 } else { repeats }, &mut rng);
            let gflops = flops / seconds / 1e9;
            cpu_xs.push(n as f32);
            cpu_ys.push(gflops as f32);
            println!("bench gemm n={} device=Cpu seconds={:.5} gflops={:.1}", n, seconds, gflops);
            format!("{}, {:.0} GFLOP/s", fmt_ms(seconds), gflops)
        } else {
            String::from("skipped")
        };
        let cuda_text = if use_cuda {
            let seconds = time_gemm(n, Device::Cuda, repeats * 4, &mut rng);
            let gflops = flops / seconds / 1e9;
            cuda_xs.push(n as f32);
            cuda_ys.push(gflops as f32);
            println!("bench gemm n={} device=Cuda seconds={:.6} gflops={:.1}", n, seconds, gflops);
            format!("{}, {:.0} GFLOP/s", fmt_ms(seconds), gflops)
        } else {
            String::from("no device")
        };
        table.push_str(&format!("| matmul {0} x {0} x {0} (f32) | {1} | {2} |\n", n, cpu_text, cuda_text));
    }

    let (batch, tokens, dim, heads) = (64usize, 128usize, 256usize, 4usize);
    let cpu_attention = time_attention(batch, tokens, dim, heads, Device::Cpu, 2, &mut rng);
    println!("bench attention device=Cpu seconds={:.5}", cpu_attention);
    let cuda_attention_text = if use_cuda {
        let s = time_attention(batch, tokens, dim, heads, Device::Cuda, repeats * 4, &mut rng);
        println!("bench attention device=Cuda seconds={:.6}", s);
        fmt_ms(s)
    } else {
        String::from("no device")
    };
    table.push_str(&format!(
        "| attention forward + backward, [{}, {}, {}], {} heads | {} | {} |\n",
        batch, tokens, dim, heads, fmt_ms(cpu_attention), cuda_attention_text
    ));

    let cpu_step = time_mlp_step(256, Device::Cpu, 3, &mut rng);
    println!("bench mlp_step device=Cpu seconds={:.5}", cpu_step);
    let cuda_step_text = if use_cuda {
        let s = time_mlp_step(256, Device::Cuda, repeats * 4, &mut rng);
        println!("bench mlp_step device=Cuda seconds={:.6}", s);
        fmt_ms(s)
    } else {
        String::from("no device")
    };
    table.push_str(&format!("| MLP 784-512-256-10 training step, batch 256 | {} | {} |\n", fmt_ms(cpu_step), cuda_step_text));

    println!("\n{}", table);
    if std::fs::write(&format!("{}/bench.md", out_dir), table.as_bytes().to_vec()).is_err() {
        eprintln!("can't write the table");
    }
    let mut plot = LinePlot::new(900, 500);
    plot.set_title("square f32 matmul throughput").set_labels("matrix size", "GFLOP/s").set_log_y(true);
    if !cpu_xs.is_empty() {
        plot.add_series(&cpu_xs, &cpu_ys, Rgb::cycle(0), "CPU");
    }
    if !cuda_xs.is_empty() {
        plot.add_series(&cuda_xs, &cuda_ys, Rgb::cycle(1), "CUDA");
    }
    if plot.render().save(&format!("{}/gemm.png", out_dir)).is_err() {
        eprintln!("can't write the plot");
    }
    0
}
