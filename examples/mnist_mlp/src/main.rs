//! An MLP classifier on MNIST: cross-entropy training, test accuracy after every epoch, and plots of
//! the loss and the accuracy.
//!
//!     mnist_mlp --data DIR --out DIR [--device cuda|cpu] [--epochs 10] [--batch 256] [--lr 1e-3]
//!               [--hidden 512] [--seed 1] [--save PATH] [--load PATH]
//!
//! DIR holds the RTD files that tools/mnist_to_rtd writes (train and test). The parameters are saved
//! as an RTD bundle (default OUT/model.rtdb); `--load PATH --epochs 0` only measures the test accuracy
//! of a saved model, which may come from PyTorch through scripts/torch/export_weights.py.

use std::time::Instant;

use rt_data::mnist::Shuffler;
use rt_data::{Args, Mnist};
use rt_nn::{argmax_rows, cosine_schedule, Adam, Graph, Linear, Var};
use rt_plot::{LinePlot, Rgb};
use rt_tensor::{Device, Rng, Shape, Tensor};

struct Classifier {
    first: Linear,
    second: Linear,
    out: Linear,
}

impl Classifier {
    fn new(g: &mut Graph, inputs: usize, hidden: usize, classes: usize, rng: &mut Rng) -> Classifier {
        Classifier {
            first: Linear::new(g, "first", inputs, hidden, true, rng),
            second: Linear::new(g, "second", hidden, hidden / 2, true, rng),
            out: Linear::new(g, "out", hidden / 2, classes, true, rng),
        }
    }

    fn forward(&self, g: &mut Graph, x: Var) -> Var {
        let h = self.first.forward(g, x);
        let h = g.relu(h);
        let h = self.second.forward(g, h);
        let h = g.relu(h);
        self.out.forward(g, h)
    }
}

/// The fraction of `mnist`'s images the model labels correctly, in batches of 1000.
fn accuracy(g: &mut Graph, model: &Classifier, mnist: &Mnist, device: Device) -> f32 {
    let pixels = mnist.pixels();
    let mut correct = 0usize;
    let mut start = 0;
    while start < mnist.count {
        let end = (start + 1000).min(mnist.count);
        let indices: Vec<usize> = (start..end).collect();
        let batch = mnist.batch(&indices);
        let x = g.input(Tensor::from_slice(Shape::d2(batch.size, pixels), &batch.images, device));
        let logits = model.forward(g, x);
        let predicted = argmax_rows(&g.value(logits).to_vec(), 10);
        for i in 0..batch.size {
            if predicted[i] as i32 == batch.labels[i] {
                correct += 1;
            }
        }
        g.reset();
        start = end;
    }
    correct as f32 / mnist.count as f32
}

fn main() -> u8 {
    let args = Args::from_env();
    let data_dir = args.text("data", "data/mnist");
    let out_dir = args.text("out", "outputs/mnist_mlp");
    let device = match Device::parse(&args.text("device", "cuda")) {
        Some(d) => d,
        None => {
            eprintln!("--device must be cpu or cuda");
            return 2;
        }
    };
    let epochs = args.usize("epochs", 10);
    let batch_size = args.usize("batch", 256);
    let peak_lr = args.f32("lr", 1e-3);
    let hidden = args.usize("hidden", 512);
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
    let model = Classifier::new(&mut g, pixels, hidden, 10, &mut rng);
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
    println!("mlp {}-{}-{}-10 with {} parameters on {:?}; {} training and {} test images", pixels, hidden, hidden / 2, g.parameter_values(), device, train.count, test.count);

    let mut shuffler = Shuffler::new(train.count, batch_size, seed);
    let steps_per_epoch = shuffler.batches_per_epoch();
    let total = epochs * steps_per_epoch;
    let warmup = (total / 20).max(10);
    let mut losses: Vec<f32> = Vec::with_capacity(total);
    let mut steps: Vec<f32> = Vec::with_capacity(total);
    let mut epoch_marks: Vec<f32> = Vec::new();
    let mut test_accuracies: Vec<f32> = Vec::new();
    let mut train_accuracies: Vec<f32> = Vec::new();
    let mut epoch_correct = 0usize;
    let mut epoch_seen = 0usize;
    let started = Instant::now();
    for step in 0..total {
        let indices: Vec<usize> = shuffler.next_batch().to_vec();
        let batch = train.batch(&indices);
        let x = g.input(Tensor::from_slice(Shape::d2(batch_size, pixels), &batch.images, device));
        let logits = model.forward(&mut g, x);
        let loss = g.cross_entropy(logits, &batch.labels);
        let loss_value = g.value(loss).to_vec()[0];
        let predicted = argmax_rows(&g.value(logits).to_vec(), 10);
        for i in 0..batch_size {
            if predicted[i] as i32 == batch.labels[i] {
                epoch_correct += 1;
            }
        }
        epoch_seen += batch_size;
        g.backward(loss);
        adam.step(&mut g, cosine_schedule(step, total, warmup, peak_lr, 0.05));
        g.reset();
        losses.push(loss_value);
        steps.push(step as f32);
        if (step + 1) % steps_per_epoch == 0 {
            let epoch = (step + 1) / steps_per_epoch;
            let test_accuracy = accuracy(&mut g, &model, &test, device);
            let train_accuracy = epoch_correct as f32 / epoch_seen as f32;
            epoch_correct = 0;
            epoch_seen = 0;
            epoch_marks.push(epoch as f32);
            test_accuracies.push(test_accuracy);
            train_accuracies.push(train_accuracy);
            println!(
                "epoch {:>2}/{} loss {:.4} train acc {:.2}% test acc {:.2}% {:.1} s",
                epoch,
                epochs,
                loss_value,
                100.0 * train_accuracy,
                100.0 * test_accuracy,
                started.elapsed().as_secs_f64()
            );
        }
    }
    let seconds = started.elapsed().as_secs_f64();
    if device == Device::Cuda {
        rt_tensor::cuda_sync();
    }
    let final_accuracy = if test_accuracies.is_empty() {
        // No training: measure the loaded model once.
        let test_accuracy = accuracy(&mut g, &model, &test, device);
        println!("test acc {:.2}%", 100.0 * test_accuracy);
        test_accuracy
    } else {
        test_accuracies[test_accuracies.len() - 1]
    };

    if total > 0 {
        let mut plot = LinePlot::new(900, 500);
        plot.set_title("mnist_mlp: cross-entropy loss").set_labels("step", "loss").set_log_y(true);
        plot.add_series(&steps, &losses, Rgb::cycle(0), "train");
        if plot.render().save(&format!("{}/loss.png", out_dir)).is_err() {
            eprintln!("can't write the loss plot");
        }
        let mut plot = LinePlot::new(900, 500);
        plot.set_title("mnist_mlp: accuracy per epoch").set_labels("epoch", "accuracy");
        plot.add_series(&epoch_marks, &train_accuracies, Rgb::cycle(1), "train");
        plot.add_series(&epoch_marks, &test_accuracies, Rgb::cycle(0), "test");
        if plot.render().save(&format!("{}/accuracy.png", out_dir)).is_err() {
            eprintln!("can't write the accuracy plot");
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
        "summary example=mnist_mlp device={:?} seconds={:.1} throughput={:.0} unit=images/s peak_mib={:.0} metric=test_accuracy value={:.4}",
        device,
        seconds,
        (total * batch_size) as f64 / seconds,
        peak_mib,
        final_accuracy
    );
    0
}
