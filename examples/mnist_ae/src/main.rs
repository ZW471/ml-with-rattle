//! An autoencoder with a 2-d latent space on MNIST: reconstructions, the latent space of the test set
//! colored by class, and the decoder's image manifold over a grid of latent points.
//!
//!     mnist_ae --data DIR --out DIR [--device cuda|cpu] [--epochs 20] [--batch 256] [--lr 1e-3] [--seed 1]
//!              [--save PATH] [--load PATH]
//!
//! DIR holds the RTD files that tools/mnist_to_rtd writes (train and test). The parameters are saved
//! as an RTD bundle (default OUT/model.rtdb); `--load PATH --epochs 0` only evaluates a saved model
//! and draws its figures.

use std::time::Instant;

use rt_data::mnist::Shuffler;
use rt_data::{Args, Mnist};
use rt_nn::{cosine_schedule, Adam, Graph, Linear, Var};
use rt_plot::{image_grid, LinePlot, Rgb};
use rt_tensor::{Device, Rng, Shape, Tensor};

struct Autoencoder {
    enc1: Linear,
    enc2: Linear,
    enc3: Linear,
    dec1: Linear,
    dec2: Linear,
    dec3: Linear,
}

impl Autoencoder {
    fn new(g: &mut Graph, pixels: usize, rng: &mut Rng) -> Autoencoder {
        Autoencoder {
            enc1: Linear::new(g, "enc1", pixels, 256, true, rng),
            enc2: Linear::new(g, "enc2", 256, 64, true, rng),
            enc3: Linear::new(g, "enc3", 64, 2, true, rng),
            dec1: Linear::new(g, "dec1", 2, 64, true, rng),
            dec2: Linear::new(g, "dec2", 64, 256, true, rng),
            dec3: Linear::new(g, "dec3", 256, pixels, true, rng),
        }
    }

    fn encode(&self, g: &mut Graph, x: Var) -> Var {
        let h = self.enc1.forward(g, x);
        let h = g.silu(h);
        let h = self.enc2.forward(g, h);
        let h = g.silu(h);
        self.enc3.forward(g, h)
    }

    /// Images in [-1, 1].
    fn decode(&self, g: &mut Graph, z: Var) -> Var {
        let h = self.dec1.forward(g, z);
        let h = g.silu(h);
        let h = self.dec2.forward(g, h);
        let h = g.silu(h);
        let h = self.dec3.forward(g, h);
        g.tanh(h)
    }
}

/// Latent codes and reconstructions of `mnist`'s first `count` images.
fn encode_set(g: &mut Graph, model: &Autoencoder, mnist: &Mnist, count: usize, device: Device) -> (Vec<f32>, Vec<f32>, f32) {
    let pixels = mnist.pixels();
    let mut latents: Vec<f32> = Vec::with_capacity(count * 2);
    let mut reconstructions: Vec<f32> = Vec::with_capacity(count * pixels);
    let mut error = 0.0f64;
    let mut start = 0;
    while start < count {
        let end = (start + 1000).min(count);
        let indices: Vec<usize> = (start..end).collect();
        let batch = mnist.batch(&indices);
        let x = g.input(Tensor::from_slice(Shape::d2(batch.size, pixels), &batch.images, device));
        let z = model.encode(g, x);
        let y = model.decode(g, z);
        latents.extend_from_slice(&g.value(z).to_vec());
        let out = g.value(y).to_vec();
        for i in 0..out.len() {
            let d = out[i] - batch.images[i];
            error += (d * d) as f64;
        }
        reconstructions.extend_from_slice(&out);
        g.reset();
        start = end;
    }
    (latents, reconstructions, (error / (count * pixels) as f64) as f32)
}

fn main() -> u8 {
    let args = Args::from_env();
    let data_dir = args.text("data", "data/mnist");
    let out_dir = args.text("out", "outputs/mnist_ae");
    let device = match Device::parse(&args.text("device", "cuda")) {
        Some(d) => d,
        None => {
            eprintln!("--device must be cpu or cuda");
            return 2;
        }
    };
    let epochs = args.usize("epochs", 20);
    let batch_size = args.usize("batch", 256);
    let peak_lr = args.f32("lr", 1e-3);
    let seed = args.usize("seed", 1) as u64;
    let save_path = args.text("save", "");
    let load_path = args.text("load", "");
    if device == Device::Cuda {
        if !rt_tensor::cuda_available() {
            eprintln!("no CUDA device is visible");
            return 1;
        }
        rt_tensor::cuda_init(0);
    }
    if std::fs::create_dir_all(&out_dir).is_err() {
        eprintln!("can't create {}", out_dir);
        return 1;
    }
    let train = match Mnist::load(&data_dir, "train") {
        Ok(m) => m,
        Err(message) => {
            eprintln!("can't load MNIST from {}: {}", data_dir, message);
            return 1;
        }
    };
    let test = match Mnist::load(&data_dir, "test") {
        Ok(m) => m,
        Err(message) => {
            eprintln!("can't load the MNIST test set from {}: {}", data_dir, message);
            return 1;
        }
    };
    if batch_size == 0 || batch_size > train.count {
        eprintln!("--batch must be between 1 and {}", train.count);
        return 2;
    }
    let pixels = train.pixels();
    let mut rng = Rng::new(seed);
    let mut g = Graph::new(device);
    let model = Autoencoder::new(&mut g, pixels, &mut rng);
    if !load_path.is_empty() {
        match rt_nn::checkpoint::load(&mut g, &load_path) {
            Ok(()) => println!("loaded the parameters from {}", load_path),
            Err(message) => {
                eprintln!("{}", message);
                return 1;
            }
        }
    }
    let mut adam = Adam::new(&g, peak_lr, 0.9, 0.999, 1e-8, 0.0);
    println!("autoencoder {}-256-64-2-64-256-{} with {} parameters on {:?}", pixels, pixels, g.parameter_values(), device);

    let mut shuffler = Shuffler::new(train.count, batch_size, seed);
    let steps_per_epoch = shuffler.batches_per_epoch();
    let total = epochs * steps_per_epoch;
    let warmup = (total / 20).max(10);
    let mut losses: Vec<f32> = Vec::with_capacity(total);
    let mut steps: Vec<f32> = Vec::with_capacity(total);
    let started = Instant::now();
    for step in 0..total {
        let indices: Vec<usize> = shuffler.next_batch().to_vec();
        let batch = train.batch(&indices);
        let x = g.input(Tensor::from_slice(Shape::d2(batch_size, pixels), &batch.images, device));
        let z = model.encode(&mut g, x);
        let y = model.decode(&mut g, z);
        let loss = g.mse(y, x);
        let loss_value = g.value(loss).to_vec()[0];
        g.backward(loss);
        adam.step(&mut g, cosine_schedule(step, total, warmup, peak_lr, 0.05));
        g.reset();
        losses.push(loss_value);
        steps.push(step as f32);
        if (step + 1) % steps_per_epoch == 0 {
            println!("epoch {:>2}/{} loss {:.4} {:.1} s", (step + 1) / steps_per_epoch, epochs, loss_value, started.elapsed().as_secs_f64());
        }
    }
    let seconds = started.elapsed().as_secs_f64();
    if device == Device::Cuda {
        rt_tensor::cuda_sync();
    }

    // Test-set latents, reconstructions and error.
    let shown = test.count.min(5000);
    let (latents, reconstructions, test_mse) = encode_set(&mut g, &model, &test, shown, device);
    println!("test reconstruction mse {:.4} over {} images", test_mse, shown);

    // Originals above their reconstructions, one digit per column.
    {
        let mut picks: Vec<usize> = Vec::new();
        for digit in 0..10u8 {
            let mut i = 0;
            while i < shown {
                if test.labels[i] == digit {
                    picks.push(i);
                    break;
                }
                i += 1;
            }
        }
        let mut images: Vec<f32> = Vec::with_capacity(20 * pixels);
        let originals = test.batch(&picks);
        images.extend_from_slice(&originals.images);
        for &i in picks.iter() {
            images.extend_from_slice(&reconstructions[i * pixels..(i + 1) * pixels]);
        }
        let mut labels: Vec<String> = Vec::new();
        for &i in picks.iter() {
            labels.push(format!("{}", test.labels[i]));
        }
        for &i in picks.iter() {
            labels.push(format!("{}'", test.labels[i]));
        }
        let canvas = image_grid(&images, 2, picks.len(), test.rows, test.cols, -1.0, 1.0, Some(labels.as_slice()));
        if canvas.save(&format!("{}/reconstructions.png", out_dir)).is_err() {
            eprintln!("can't write the reconstructions");
        }
    }

    // The latent space, colored by class.
    {
        let mut plot = LinePlot::new(900, 900);
        plot.set_title("mnist_ae: 2-d latent space of the test set").set_labels("z1", "z2");
        for digit in 0..10i32 {
            let mut xs: Vec<f32> = Vec::new();
            let mut ys: Vec<f32> = Vec::new();
            for i in 0..shown {
                if test.labels[i] as i32 == digit {
                    xs.push(latents[2 * i]);
                    ys.push(latents[2 * i + 1]);
                }
            }
            plot.add_scatter(&xs, &ys, Rgb::cycle(digit as usize), &format!("{}", digit));
        }
        if plot.render().save(&format!("{}/latent.png", out_dir)).is_err() {
            eprintln!("can't write the latent plot");
        }
    }

    // The decoder over a grid of latent points spanning the latent cloud.
    {
        let side = 12usize;
        let mut lo = [f32::INFINITY, f32::INFINITY];
        let mut hi = [f32::NEG_INFINITY, f32::NEG_INFINITY];
        for i in 0..shown {
            for k in 0..2 {
                lo[k] = lo[k].min(latents[2 * i + k]);
                hi[k] = hi[k].max(latents[2 * i + k]);
            }
        }
        let mut points: Vec<f32> = Vec::with_capacity(side * side * 2);
        for row in 0..side {
            for col in 0..side {
                points.push(lo[0] + (hi[0] - lo[0]) * col as f32 / (side - 1) as f32);
                points.push(hi[1] - (hi[1] - lo[1]) * row as f32 / (side - 1) as f32);
            }
        }
        let z = g.input(Tensor::from_slice(Shape::d2(side * side, 2), &points, device));
        let decoded = model.decode(&mut g, z);
        let images = g.value(decoded).to_vec();
        g.reset();
        let canvas = image_grid(&images, side, side, test.rows, test.cols, -1.0, 1.0, None);
        if canvas.save(&format!("{}/manifold.png", out_dir)).is_err() {
            eprintln!("can't write the manifold");
        }
    }

    if total > 0 {
        let mut plot = LinePlot::new(900, 500);
        plot.set_title("mnist_ae: reconstruction loss").set_labels("step", "mse").set_log_y(true);
        plot.add_series(&steps, &losses, Rgb::cycle(0), "train");
        if plot.render().save(&format!("{}/loss.png", out_dir)).is_err() {
            eprintln!("can't write the loss plot");
        }
    }
    // After training, the parameters go to --save or OUT/model.rtdb; a run without training writes
    // nothing unless --save asks for it.
    if total > 0 || !save_path.is_empty() {
        let checkpoint = if save_path.is_empty() { format!("{}/model.rtdb", out_dir) } else { save_path.clone() };
        match rt_nn::checkpoint::save(&g, &checkpoint) {
            Ok(()) => println!("saved the parameters to {}", checkpoint),
            Err(message) => eprintln!("{}", message),
        }
    }
    let peak_mib = if device == Device::Cuda { rt_tensor::cuda_bytes_peak() as f64 / 1048576.0 } else { 0.0 };
    println!(
        "summary example=mnist_ae device={:?} seconds={:.1} throughput={:.0} unit=images/s peak_mib={:.0} metric=test_mse value={:.4}",
        device,
        seconds,
        (total * batch_size) as f64 / seconds,
        peak_mib,
        test_mse
    );
    0
}
