//! Trains a ViT flow-matching model on MNIST and generates digits of each class.
//!
//!     mnist_flow --data DIR --out DIR [--device cuda|cpu] [--epochs N] [--batch N] [--lr F]
//!                [--dim N] [--depth N] [--heads N] [--patch N] [--mlp N] [--steps N] [--cfg F]
//!                [--seed N] [--tf32 0|1] [--limit N] [--log-every N] [--sample-every N]
//!                [--save PATH] [--load PATH]
//!
//! The parameters are saved as an RTD bundle (default OUT/model.rtdb); `--load PATH --epochs 0` only
//! samples from a saved model built with the same --dim/--depth/--heads/--patch.
//!
//! DIR for --data holds train_images.rtd and train_labels.rtd (see tools/mnist_to_rtd). The output
//! folder receives loss.png, real.png and samples_*.png.

mod model;

use std::time::Instant;

use model::{time_features, Config, FlowVit};
use rt_data::mnist::Shuffler;
use rt_data::Mnist;
use rt_nn::{cosine_schedule, Adam, Graph};
use rt_plot::{image_grid, Canvas, ImageGrid, LinePlot, Rgb};
use rt_tensor::{Device, Rng, Shape, Tensor};

/// The value after `--name`, or `default`.
fn arg(args: &[String], name: &str, default: &str) -> String {
    let flag = format!("--{}", name);
    let mut i = 1;
    while i + 1 < args.len() {
        if args[i] == flag {
            return args[i + 1].clone();
        }
        i += 1;
    }
    String::from(default)
}

fn arg_usize(args: &[String], name: &str, default: usize) -> usize {
    let text = arg(args, name, "");
    if text.is_empty() {
        return default;
    }
    match text.parse::<usize>() {
        Ok(v) => v,
        Err(_) => {
            eprintln!("--{} needs a whole number, not {}", name, text);
            std::process::exit(2);
        }
    }
}

fn arg_f32(args: &[String], name: &str, default: f32) -> f32 {
    let text = arg(args, name, "");
    if text.is_empty() {
        return default;
    }
    match text.parse::<f32>() {
        Ok(v) => v,
        Err(_) => {
            eprintln!("--{} needs a number, not {}", name, text);
            std::process::exit(2);
        }
    }
}

/// The images of `x` clamped to [-1, 1], for display.
fn clamped(x: &[f32]) -> Vec<f32> {
    let mut out = Vec::with_capacity(x.len());
    for &v in x {
        out.push(v.max(-1.0f32).min(1.0f32));
    }
    out
}

/// Generates one image per label by Euler integration of the learned velocity field from noise,
/// with classifier-free guidance of strength `cfg_scale`. Returns images in [-1, 1], flattened.
/// With `snapshot_every` > 0, also records (t, images) at t = 0, after every that many steps, and at the end.
fn sample_steps(
    g: &mut Graph,
    model: &FlowVit,
    labels: &[i32],
    steps: usize,
    cfg_scale: f32,
    rng: &mut Rng,
    snapshot_every: usize,
    snapshots: &mut Vec<(f32, Vec<f32>)>,
) -> Vec<f32> {
    let n = labels.len();
    let cfg = &model.cfg;
    let pixels = cfg.channels * cfg.image * cfg.image;
    let mut x = vec![0.0f32; n * pixels];
    rng.fill_normal(&mut x, 0.0, 1.0);
    let null_labels = vec![cfg.null_class(); n];
    let dt = 1.0 / steps as f32;
    if snapshot_every > 0 {
        snapshots.push((0.0, clamped(&x)));
    }
    for step in 0..steps {
        let t = step as f32 * dt;
        let feats = time_features(&vec![t; n], cfg.time_features);
        let x_in = g.input(Tensor::from_slice(Shape::d4(n, cfg.channels, cfg.image, cfg.image), &x, g.device));
        let f_in = g.input(Tensor::from_slice(Shape::d2(n, cfg.time_features), &feats, g.device));
        let out_cond = model.forward(g, x_in, f_in, labels);
        let v_cond = g.value(out_cond).to_vec();
        let v = if cfg_scale == 1.0 {
            v_cond
        } else {
            let out_null = model.forward(g, x_in, f_in, &null_labels);
            let v_null = g.value(out_null).to_vec();
            let mut v = Vec::with_capacity(v_cond.len());
            for i in 0..v_cond.len() {
                v.push(v_null[i] + cfg_scale * (v_cond[i] - v_null[i]));
            }
            v
        };
        g.reset();
        for i in 0..x.len() {
            x[i] += dt * v[i];
        }
        if snapshot_every > 0 && ((step + 1) % snapshot_every == 0 || step + 1 == steps) {
            snapshots.push(((step + 1) as f32 * dt, clamped(&x)));
        }
    }
    clamped(&x)
}

fn sample(g: &mut Graph, model: &FlowVit, labels: &[i32], steps: usize, cfg_scale: f32, rng: &mut Rng) -> Vec<f32> {
    let mut none: Vec<(f32, Vec<f32>)> = Vec::new();
    sample_steps(g, model, labels, steps, cfg_scale, rng, 0, &mut none)
}

/// Saves the generation process of one digit per label: a row per digit, a column per snapshot of the
/// Euler integration from noise (t = 0) to the finished image (t = 1).
fn save_trajectory(g: &mut Graph, model: &FlowVit, path: &str, digits: &[i32], steps: usize, cfg_scale: f32, rng: &mut Rng) -> Canvas {
    let pixels = model.cfg.image * model.cfg.image;
    let snapshot_every = (steps / 10).max(1);
    let mut snapshots: Vec<(f32, Vec<f32>)> = Vec::new();
    sample_steps(g, model, digits, steps, cfg_scale, rng, snapshot_every, &mut snapshots);
    let columns = snapshots.len();
    let mut images: Vec<f32> = Vec::with_capacity(digits.len() * columns * pixels);
    let mut labels: Vec<String> = Vec::with_capacity(digits.len() * columns);
    for row in 0..digits.len() {
        for (t, frame) in snapshots.iter() {
            images.extend_from_slice(&frame[row * pixels..(row + 1) * pixels]);
            labels.push(format!("t={:.1}", t));
        }
    }
    let mut grid = ImageGrid::new(digits.len(), columns, model.cfg.image, model.cfg.image);
    grid.low = -1.0;
    grid.high = 1.0;
    grid.title = String::from("from noise to digit: the Euler integration");
    let canvas = grid.render(&images, Some(labels.as_slice()));
    match canvas.save(path) {
        Ok(()) => println!("wrote {}", path),
        Err(_) => eprintln!("can't write {}", path),
    }
    canvas
}

/// One figure of three panels: the sample grid, the generation process, and the training curve.
fn save_hero(path: &str, samples: &Canvas, trajectory: &Canvas, steps: &[f32], losses: &[f32]) {
    let gap: usize = 16;
    let right_width = trajectory.width.max(500);
    let curve_height = if samples.height > trajectory.height + gap + 220 { samples.height - trajectory.height - gap } else { 300 };
    let mut plot = LinePlot::new(right_width, curve_height);
    plot.set_title("training: flow-matching loss").set_labels("step", "mse").set_log_y(true);
    plot.add_series(steps, losses, Rgb::cycle(0), "");
    let curve = plot.render();
    let height = samples.height.max(trajectory.height + gap + curve.height);
    let mut hero = Canvas::new(samples.width + gap + right_width, height, Rgb::WHITE);
    hero.blit(0, 0, samples);
    hero.blit((samples.width + gap) as i64, 0, trajectory);
    hero.blit((samples.width + gap) as i64, (trajectory.height + gap) as i64, &curve);
    match hero.save(path) {
        Ok(()) => println!("wrote {}", path),
        Err(_) => eprintln!("can't write {}", path),
    }
}

/// Saves a 10 x `per_class` grid of generated digits, one row per class.
fn save_samples(g: &mut Graph, model: &FlowVit, path: &str, per_class: usize, steps: usize, cfg_scale: f32, rng: &mut Rng) -> Canvas {
    let classes = model.cfg.classes;
    let mut labels = Vec::with_capacity(classes * per_class);
    for digit in 0..classes {
        for _ in 0..per_class {
            labels.push(digit as i32);
        }
    }
    let started = Instant::now();
    let images = sample(g, model, &labels, steps, cfg_scale, rng);
    let took = started.elapsed().as_secs_f64();
    let names: Vec<String> = labels.iter().map(|d| format!("{}", d)).collect();
    // The title goes in the grid's own header, above the images.
    let mut grid = ImageGrid::new(classes, per_class, model.cfg.image, model.cfg.image);
    grid.low = -1.0;
    grid.high = 1.0;
    grid.title = format!("{} Euler steps, guidance {}", steps, cfg_scale);
    let canvas = grid.render(&images, Some(names.as_slice()));
    match canvas.save(path) {
        Ok(()) => println!("wrote {} ({} images in {:.1} s)", path, images.len() / (model.cfg.image * model.cfg.image), took),
        Err(_) => eprintln!("can't write {}", path),
    }
    canvas
}

fn save_loss_plot(path: &str, steps: &[f32], losses: &[f32]) {
    let mut plot = LinePlot::new(900, 500);
    plot.set_title("flow matching loss").set_labels("step", "mse");
    plot.set_log_y(true);
    plot.add_series(steps, losses, Rgb::cycle(0), "train");
    // A running mean over 50 steps.
    if losses.len() > 50 {
        let mut smooth = Vec::with_capacity(losses.len());
        let mut window = 0.0f32;
        for i in 0..losses.len() {
            window += losses[i];
            if i >= 50 {
                window -= losses[i - 50];
                smooth.push(window / 50.0);
            } else {
                smooth.push(window / (i + 1) as f32);
            }
        }
        plot.add_series(steps, &smooth, Rgb::cycle(1), "mean of 50");
    }
    if plot.render().save(path).is_err() {
        eprintln!("can't write {}", path);
    }
}

fn main() -> u8 {
    let args: Vec<String> = std::env::args().collect();
    let data_dir = arg(&args, "data", "data/mnist");
    let out_dir = arg(&args, "out", "outputs");
    let device_name = arg(&args, "device", "cuda");
    let epochs = arg_usize(&args, "epochs", 30);
    let batch_size = arg_usize(&args, "batch", 256);
    let peak_lr = arg_f32(&args, "lr", 1e-3);
    let dim = arg_usize(&args, "dim", 192);
    let depth = arg_usize(&args, "depth", 6);
    let heads = arg_usize(&args, "heads", 4);
    let patch = arg_usize(&args, "patch", 4);
    let mlp_hidden = arg_usize(&args, "mlp", 2 * dim);
    let sample_steps = arg_usize(&args, "steps", 50);
    let cfg_scale = arg_f32(&args, "cfg", 2.5);
    let seed = arg_usize(&args, "seed", 1) as u64;
    let tf32 = arg_usize(&args, "tf32", 1) == 1;
    let limit = arg_usize(&args, "limit", 0);
    let log_every = arg_usize(&args, "log-every", 50);
    let sample_every = arg_usize(&args, "sample-every", 0);
    let save_path = arg(&args, "save", "");
    let load_path = arg(&args, "load", "");
    let label_dropout = 0.1f32;

    let device = match Device::parse(&device_name) {
        Some(d) => d,
        None => {
            eprintln!("--device must be cpu or cuda");
            return 2;
        }
    };
    if device == Device::Cuda {
        if !rt_tensor::cuda_available() {
            eprintln!("no CUDA device is visible");
            return 1;
        }
        rt_tensor::cuda_init(0);
        rt_tensor::cuda_set_tf32(tf32);
    }
    if std::fs::create_dir_all(&out_dir).is_err() {
        eprintln!("can't create {}", out_dir);
        return 1;
    }

    let mut mnist = match Mnist::load(&data_dir, "train") {
        Ok(m) => m,
        Err(message) => {
            eprintln!("can't load MNIST from {}: {}", data_dir, message);
            return 1;
        }
    };
    if limit > 0 && limit < mnist.count {
        mnist.count = limit;
        mnist.images.truncate(limit * mnist.pixels());
        mnist.labels.truncate(limit);
    }
    println!("{} training images of {}x{} on {:?}", mnist.count, mnist.rows, mnist.cols, device);

    if patch == 0 || heads == 0 || dim == 0 || depth == 0 || dim % heads != 0 || mnist.rows != mnist.cols || mnist.rows % patch != 0 {
        eprintln!("--patch must divide the image size ({}), --heads must divide --dim, and all must be positive", mnist.rows);
        return 2;
    }
    let cfg = Config { image: mnist.rows, channels: 1, patch, dim, depth, heads, mlp_hidden, classes: 10, time_features: 128 };
    let mut rng = Rng::new(seed);
    let mut g = Graph::new(device);
    let model = FlowVit::new(&mut g, cfg, &mut rng);
    println!(
        "model: dim {}, depth {}, heads {}, patch {} ({} tokens), {} parameters",
        dim,
        depth,
        heads,
        patch,
        model.cfg.tokens(),
        g.parameter_values()
    );
    if !load_path.is_empty() {
        match rt_nn::checkpoint::load(&mut g, &load_path) {
            Ok(()) => println!("loaded the parameters from {}", load_path),
            Err(message) => {
                eprintln!("{}", message);
                return 1;
            }
        }
    }
    let mut adam = Adam::new(&g, peak_lr, 0.9, 0.95, 1e-8, 0.01);

    // A grid of real digits for comparison.
    {
        let mut shown = Vec::with_capacity(100);
        let mut labels = Vec::with_capacity(100);
        for digit in 0..10u8 {
            let mut found = 0;
            let mut i = 0;
            while found < 10 && i < mnist.count {
                if mnist.labels[i] == digit {
                    shown.push(i);
                    labels.push(format!("{}", digit));
                    found += 1;
                }
                i += 1;
            }
        }
        let batch = mnist.batch(&shown);
        let canvas = image_grid(&batch.images, 10, 10, mnist.rows, mnist.cols, -1.0, 1.0, Some(labels.as_slice()));
        let path = format!("{}/real.png", out_dir);
        if canvas.save(&path).is_ok() {
            println!("wrote {}", path);
        }
    }

    let pixels = mnist.pixels();
    if batch_size == 0 || batch_size > mnist.count {
        eprintln!("--batch must be between 1 and the number of images ({})", mnist.count);
        return 2;
    }
    let mut shuffler = Shuffler::new(mnist.count, batch_size, seed);
    let steps_per_epoch = shuffler.batches_per_epoch();
    let total_steps = epochs * steps_per_epoch;
    let warmup = if total_steps / 20 > 10 { total_steps / 20 } else { 10 };
    println!("{} epochs of {} steps, batch {}, peak lr {}, warmup {} steps", epochs, steps_per_epoch, batch_size, peak_lr, warmup);

    let mut loss_steps: Vec<f32> = Vec::new();
    let mut losses: Vec<f32> = Vec::new();
    let mut noise = vec![0.0f32; batch_size * pixels];
    let mut mixed = vec![0.0f32; batch_size * pixels];
    let mut target = vec![0.0f32; batch_size * pixels];
    let mut times = vec![0.0f32; batch_size];
    let started = Instant::now();
    let mut extra_seconds = 0.0f64;
    let mut window_loss = 0.0f32;
    let mut window_count = 0usize;
    let mut window_started = Instant::now();

    for step in 0..total_steps {
        let indices: Vec<usize> = shuffler.next_batch().to_vec();
        let batch = mnist.batch(&indices);
        // Flow matching: x_t = (1 - t) noise + t data, target velocity = data - noise.
        rng.fill_normal(&mut noise, 0.0, 1.0);
        for b in 0..batch_size {
            times[b] = rng.uniform();
        }
        for b in 0..batch_size {
            let t = times[b];
            for p in 0..pixels {
                let i = b * pixels + p;
                let x1 = batch.images[i];
                let x0 = noise[i];
                mixed[i] = (1.0 - t) * x0 + t * x1;
                target[i] = x1 - x0;
            }
        }
        let mut labels = batch.labels.clone();
        for label in labels.iter_mut() {
            if rng.uniform() < label_dropout {
                *label = model.cfg.null_class();
            }
        }
        let feats = time_features(&times, model.cfg.time_features);

        let x_in = g.input(Tensor::from_slice(Shape::d4(batch_size, 1, mnist.rows, mnist.cols), &mixed, device));
        let f_in = g.input(Tensor::from_slice(Shape::d2(batch_size, model.cfg.time_features), &feats, device));
        let target_in = g.input(Tensor::from_slice(Shape::d4(batch_size, 1, mnist.rows, mnist.cols), &target, device));
        let predicted = model.forward(&mut g, x_in, f_in, &labels);
        let loss = g.mse(predicted, target_in);
        let loss_value = g.value(loss).to_vec()[0];
        g.backward(loss);
        let lr = cosine_schedule(step, total_steps, warmup, peak_lr, 0.05);
        adam.step(&mut g, lr);
        g.reset();

        loss_steps.push(step as f32);
        losses.push(loss_value);
        window_loss += loss_value;
        window_count += 1;
        if (log_every > 0 && (step + 1) % log_every == 0) || step + 1 == total_steps {
            let seconds = window_started.elapsed().as_secs_f64();
            println!(
                "step {:>6}/{} epoch {:>3} loss {:.4} lr {:.2e} {:.1} steps/s {:.0} s elapsed",
                step + 1,
                total_steps,
                step / steps_per_epoch + 1,
                window_loss / window_count as f32,
                lr,
                window_count as f64 / seconds,
                started.elapsed().as_secs_f64()
            );
            window_loss = 0.0;
            window_count = 0;
            window_started = Instant::now();
        }
        let epoch_end = (step + 1) % steps_per_epoch == 0;
        let sample_now = sample_every > 0 && (step + 1) % sample_every == 0;
        if epoch_end || sample_now {
            let extra_started = Instant::now();
            save_loss_plot(&format!("{}/loss.png", out_dir), &loss_steps, &losses);
            if epoch_end {
                let epoch = (step + 1) / steps_per_epoch;
                save_samples(&mut g, &model, &format!("{}/samples_epoch_{:02}.png", out_dir, epoch), 10, sample_steps, cfg_scale, &mut rng);
            } else {
                save_samples(&mut g, &model, &format!("{}/samples_step_{:06}.png", out_dir, step + 1), 10, sample_steps, cfg_scale, &mut rng);
            }
            extra_seconds += extra_started.elapsed().as_secs_f64();
        }
    }
    let train_seconds = started.elapsed().as_secs_f64() - extra_seconds;

    if total_steps > 0 {
        save_loss_plot(&format!("{}/loss.png", out_dir), &loss_steps, &losses);
    }
    let samples_canvas = save_samples(&mut g, &model, &format!("{}/samples_final.png", out_dir), 10, sample_steps, cfg_scale, &mut rng);
    // Also one grid without guidance, for comparison.
    save_samples(&mut g, &model, &format!("{}/samples_final_no_cfg.png", out_dir), 10, sample_steps, 1.0, &mut rng);
    let trajectory = save_trajectory(&mut g, &model, &format!("{}/trajectory.png", out_dir), &[0, 2, 5, 7, 9], sample_steps, cfg_scale, &mut rng);
    save_hero(&format!("{}/hero.png", out_dir), &samples_canvas, &trajectory, &loss_steps, &losses);
    // After training, the parameters go to --save or OUT/model.rtdb; a run without training writes
    // nothing unless --save asks for it.
    if total_steps > 0 || !save_path.is_empty() {
        let checkpoint = if save_path.is_empty() { format!("{}/model.rtdb", out_dir) } else { save_path.clone() };
        match rt_nn::checkpoint::save(&g, &checkpoint) {
            Ok(()) => println!("saved the parameters to {}", checkpoint),
            Err(message) => eprintln!("{}", message),
        }
    }
    if device == Device::Cuda {
        rt_tensor::cuda_sync();
        rt_tensor::cuda_profile_report();
        println!("device memory in use at the end: {} MiB", rt_tensor::cuda_bytes_in_use() / (1 << 20));
    }
    let peak_mib = if device == Device::Cuda { rt_tensor::cuda_bytes_peak() as f64 / 1048576.0 } else { 0.0 };
    let last_loss = if losses.is_empty() { 0.0 } else { losses[losses.len() - 1] };
    println!(
        "summary example=mnist_flow device={:?} seconds={:.1} throughput={:.0} unit=images/s peak_mib={:.0} metric=final_loss value={:.4}",
        device,
        train_seconds,
        if total_steps == 0 { 0.0 } else { (total_steps * batch_size) as f64 / train_seconds },
        peak_mib,
        last_loss
    );
    println!("done in {:.0} s", started.elapsed().as_secs_f64());
    0
}
