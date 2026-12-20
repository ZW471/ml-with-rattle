//! A character-level GPT on tiny Shakespeare: causal attention, token and position embeddings,
//! next-character cross-entropy, a validation loss, and sampling with a temperature.
//!
//!     tiny_shakespeare --data DIR --out DIR [--device cuda|cpu] [--steps 3000] [--batch 64] [--block 128]
//!                      [--dim 192] [--depth 4] [--heads 4] [--lr 1e-3] [--eval-every 250]
//!                      [--sample-chars 600] [--temperature 0.8] [--seed 1] [--save PATH] [--load PATH]
//!
//! DIR holds tokens.rtd and vocab.rtd, written by tools/text_to_rtd. The parameters are saved as an
//! RTD bundle (default OUT/model.rtdb); `--load PATH --steps 0` only measures the validation loss of
//! a saved model (built with the same --block/--dim/--depth/--heads) and samples from it.

use std::time::Instant;

use rt_data::{Args, Rtd};
use rt_nn::{cosine_schedule, sub, Adam, Attention, Embedding, GluMlp, Graph, LayerNorm, Linear, Var};
use rt_plot::{LinePlot, Rgb};
use rt_tensor::{BinOp, Device, Rng, Shape, Tensor};

struct Block {
    norm1: LayerNorm,
    attention: Attention,
    norm2: LayerNorm,
    mlp: GluMlp,
}

struct Gpt {
    vocab: usize,
    block: usize,
    dim: usize,
    tokens: Embedding,
    /// Learned positions, flattened to [block * dim].
    position: Var,
    blocks: Vec<Block>,
    norm: LayerNorm,
    head: Linear,
}

impl Gpt {
    fn new(g: &mut Graph, vocab: usize, block: usize, dim: usize, depth: usize, heads: usize, rng: &mut Rng) -> Gpt {
        let tokens = Embedding::new(g, "tokens", vocab, dim, 0.02, rng);
        let position = g.param("position", Tensor::randn(Shape::d1(block * dim), 0.02, rng, g.device));
        let mut blocks = Vec::with_capacity(depth);
        for i in 0..depth {
            let name = format!("blocks.{}", i);
            blocks.push(Block {
                norm1: LayerNorm::new(g, &sub(&name, "norm1"), dim, true),
                attention: Attention::new_causal(g, &sub(&name, "attention"), dim, heads, rng),
                norm2: LayerNorm::new(g, &sub(&name, "norm2"), dim, true),
                mlp: GluMlp::new(g, &sub(&name, "mlp"), dim, 2 * dim, rng),
            });
        }
        let norm = LayerNorm::new(g, "norm", dim, true);
        let head = Linear::new(g, "head", dim, vocab, false, rng);
        Gpt { vocab, block, dim, tokens, position, blocks, norm, head }
    }

    /// Logits [batch * block, vocab] for `batch` sequences of `block` tokens, laid out one after another.
    fn forward(&self, g: &mut Graph, tokens: &[i32], batch: usize) -> Var {
        assert!(tokens.len() == batch * self.block, "the model takes whole blocks");
        let embedded = self.tokens.forward(g, tokens);
        let flat = g.reshape(embedded, Shape::d2(batch, self.block * self.dim));
        let positioned = g.bcast_row(BinOp::Add, flat, self.position);
        let mut h = g.reshape(positioned, Shape::d3(batch, self.block, self.dim));
        for block in self.blocks.iter() {
            let normed = block.norm1.forward(g, h);
            let attended = block.attention.forward(g, normed);
            h = g.add(h, attended);
            let normed = block.norm2.forward(g, h);
            let fed = block.mlp.forward(g, normed);
            h = g.add(h, fed);
        }
        let normed = self.norm.forward(g, h);
        let logits = self.head.forward(g, normed);
        g.reshape(logits, Shape::d2(batch * self.block, self.vocab))
    }
}

/// `batch` random windows of the text: the inputs, then the targets shifted by one character.
fn windows(text: &[i32], batch: usize, block: usize, rng: &mut Rng) -> (Vec<i32>, Vec<i32>) {
    let mut xs = Vec::with_capacity(batch * block);
    let mut ys = Vec::with_capacity(batch * block);
    for _ in 0..batch {
        let offset = rng.below(text.len() - block - 1);
        xs.extend_from_slice(&text[offset..offset + block]);
        ys.extend_from_slice(&text[offset + 1..offset + block + 1]);
    }
    (xs, ys)
}

/// The mean cross-entropy over `batches` random batches of `text`, without training.
fn evaluate(g: &mut Graph, model: &Gpt, text: &[i32], batch: usize, batches: usize, rng: &mut Rng) -> f32 {
    let mut total = 0.0f32;
    for _ in 0..batches {
        let (xs, ys) = windows(text, batch, model.block, rng);
        let logits = model.forward(g, &xs, batch);
        let loss = g.cross_entropy(logits, &ys);
        total += g.value(loss).to_vec()[0];
        g.reset();
    }
    total / batches as f32
}

/// Continues `prompt` (at least one block long) by `count` characters, sampling with `temperature`.
fn sample(g: &mut Graph, model: &Gpt, prompt: &[i32], count: usize, temperature: f32, rng: &mut Rng) -> Vec<i32> {
    let block = model.block;
    let mut context: Vec<i32> = prompt[prompt.len() - block..].to_vec();
    let mut out: Vec<i32> = Vec::with_capacity(count);
    for _ in 0..count {
        let logits = model.forward(g, &context, 1);
        let values = g.value(logits).to_vec();
        g.reset();
        let last = &values[(block - 1) * model.vocab..block * model.vocab];
        let mut best = f32::NEG_INFINITY;
        for &v in last {
            if v > best {
                best = v;
            }
        }
        let mut weights: Vec<f32> = Vec::with_capacity(model.vocab);
        let mut sum = 0.0f32;
        for &v in last {
            let w = ((v - best) / temperature).exp();
            weights.push(w);
            sum += w;
        }
        let mut u = rng.uniform() * sum;
        let mut pick = model.vocab - 1;
        for (i, &w) in weights.iter().enumerate() {
            if u < w {
                pick = i;
                break;
            }
            u -= w;
        }
        out.push(pick as i32);
        context.remove(0);
        context.push(pick as i32);
    }
    out
}

fn decode(tokens: &[i32], vocab: &[i32]) -> String {
    let mut text = String::new();
    for &t in tokens {
        text.push(vocab[t as usize] as u8 as char);
    }
    text
}

fn main() -> u8 {
    let args = Args::from_env();
    let data_dir = args.text("data", "data/tinyshakespeare");
    let out_dir = args.text("out", "outputs/tiny_shakespeare");
    let device = match Device::parse(&args.text("device", "cuda")) {
        Some(d) => d,
        None => {
            eprintln!("--device must be cpu or cuda");
            return 2;
        }
    };
    let steps = args.usize("steps", 3000);
    let batch = args.usize("batch", 64);
    let block = args.usize("block", 128);
    let dim = args.usize("dim", 192);
    let depth = args.usize("depth", 4);
    let heads = args.usize("heads", 4);
    let peak_lr = args.f32("lr", 1e-3);
    let eval_every = args.usize("eval-every", 250);
    let sample_chars = args.usize("sample-chars", 600);
    let temperature = args.f32("temperature", 0.8);
    let seed = args.usize("seed", 1) as u64;
    let save_path = args.text("save", "");
    let load_path = args.text("load", "");
    if heads == 0 || dim % heads != 0 || block == 0 || batch == 0 {
        eprintln!("--heads must divide --dim, and --block and --batch must be positive");
        return 2;
    }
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
    let tokens = match Rtd::load(&format!("{}/tokens.rtd", data_dir)) {
        Ok(rtd) => rtd.to_i32(),
        Err(message) => {
            eprintln!("can't load tokens: {}", message);
            return 1;
        }
    };
    let vocab = match Rtd::load(&format!("{}/vocab.rtd", data_dir)) {
        Ok(rtd) => rtd.to_i32(),
        Err(message) => {
            eprintln!("can't load the vocabulary: {}", message);
            return 1;
        }
    };
    let split = tokens.len() * 9 / 10;
    let train = &tokens[..split];
    let validation = &tokens[split..];
    if train.len() <= block + 1 || validation.len() <= block + 1 {
        eprintln!("the text is too short for --block {}", block);
        return 2;
    }

    let mut rng = Rng::new(seed);
    let mut g = Graph::new(device);
    let model = Gpt::new(&mut g, vocab.len(), block, dim, depth, heads, &mut rng);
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
    println!(
        "gpt: vocabulary {}, block {}, dim {}, depth {}, heads {}, {} parameters on {:?}; {} training and {} validation characters",
        vocab.len(),
        block,
        dim,
        depth,
        heads,
        g.parameter_values(),
        device,
        train.len(),
        validation.len()
    );

    let warmup = (steps / 20).max(10);
    let mut losses: Vec<f32> = Vec::with_capacity(steps);
    let mut loss_steps: Vec<f32> = Vec::with_capacity(steps);
    let mut val_steps: Vec<f32> = Vec::new();
    let mut val_losses: Vec<f32> = Vec::new();
    let started = Instant::now();
    let mut eval_seconds = 0.0f64;
    for step in 0..steps {
        let (xs, ys) = windows(train, batch, block, &mut rng);
        let logits = model.forward(&mut g, &xs, batch);
        let loss = g.cross_entropy(logits, &ys);
        let loss_value = g.value(loss).to_vec()[0];
        g.backward(loss);
        adam.step(&mut g, cosine_schedule(step, steps, warmup, peak_lr, 0.1));
        g.reset();
        losses.push(loss_value);
        loss_steps.push(step as f32);
        if (step + 1) % eval_every == 0 || step + 1 == steps {
            let eval_started = Instant::now();
            let val_loss = evaluate(&mut g, &model, validation, batch, 8, &mut rng);
            eval_seconds += eval_started.elapsed().as_secs_f64();
            val_steps.push((step + 1) as f32);
            val_losses.push(val_loss);
            println!("step {:>5}/{} train loss {:.4} val loss {:.4} {:.1} s", step + 1, steps, loss_value, val_loss, started.elapsed().as_secs_f64());
        }
    }
    let seconds = started.elapsed().as_secs_f64() - eval_seconds;
    if device == Device::Cuda {
        rt_tensor::cuda_sync();
        rt_tensor::cuda_profile_report();
    }
    let final_val = if val_losses.is_empty() {
        // No training: measure the loaded model once.
        let val_loss = evaluate(&mut g, &model, validation, batch, 8, &mut rng);
        println!("val loss {:.4}", val_loss);
        val_loss
    } else {
        val_losses[val_losses.len() - 1]
    };

    let generated = sample(&mut g, &model, validation, sample_chars, temperature, &mut rng);
    let text = decode(&generated, &vocab);
    println!("--- sample (temperature {}) ---\n{}\n---", temperature, text);
    if std::fs::write(&format!("{}/sample.txt", out_dir), text.as_bytes().to_vec()).is_err() {
        eprintln!("can't write the sample");
    }

    if steps > 0 {
        let mut plot = LinePlot::new(900, 500);
        plot.set_title("tiny_shakespeare: next-character cross-entropy").set_labels("step", "loss");
        plot.add_series(&loss_steps, &losses, Rgb::cycle(0), "train");
        plot.add_series(&val_steps, &val_losses, Rgb::cycle(1), "validation");
        if plot.render().save(&format!("{}/loss.png", out_dir)).is_err() {
            eprintln!("can't write the loss plot");
        }
    }
    // After training, the parameters go to --save or OUT/model.rtdb; a run without training writes
    // nothing unless --save asks for it.
    if steps > 0 || !save_path.is_empty() {
        let checkpoint = if save_path.is_empty() { format!("{}/model.rtdb", out_dir) } else { save_path.clone() };
        match rt_nn::checkpoint::save(&g, &checkpoint) {
            Ok(()) => println!("saved the parameters to {}", checkpoint),
            Err(message) => eprintln!("{}", message),
        }
    }
    let peak_mib = if device == Device::Cuda { rt_tensor::cuda_bytes_peak() as f64 / 1048576.0 } else { 0.0 };
    println!(
        "summary example=tiny_shakespeare device={:?} seconds={:.1} throughput={:.0} unit=tokens/s peak_mib={:.0} metric=val_loss value={:.4}",
        device,
        seconds,
        (steps * batch * block) as f64 / seconds,
        peak_mib,
        final_val
    );
    0
}
