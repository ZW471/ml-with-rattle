//! A graph neural network that recovers planted communities in a random graph: message passing with
//! `Graph::scatter_add` over the edges, against a perceptron on the same node features without the graph.
//!
//!     sbm_gnn --out DIR [--device cuda|cpu] [--nodes 2000] [--communities 5] [--degree 10] [--mix 0.15]
//!             [--features 16] [--noise 3.0] [--hidden 64] [--epochs 200] [--lr 1e-2] [--seed 1]
//!             [--save PATH] [--load PATH]
//!
//! The graph is a stochastic block model: `nodes` nodes in `communities` blocks of equal size, an average
//! of `degree` undirected edges per node, a fraction `mix` of them between blocks. A node's features are
//! its block's mean vector plus Gaussian noise of standard deviation `noise`, so the features alone tell
//! the block only roughly; averaged over the neighbours, most of which are in the same block, they tell
//! it well, and that average is what the network computes with a gather along the edges and a
//! `scatter_add` at their destinations. A random half of the nodes is used for training, the other
//! half for the test accuracy.
//!
//! The program writes the graph as RTD files (`src.rtd`, `dst.rtd`, `features.rtd`, `labels.rtd`,
//! `train.rtd`), which the PyTorch twin reads, the parameters as an RTD bundle (default OUT/model.rtdb;
//! `--load PATH --epochs 0` only evaluates), `features.png` (the features projected onto the plane of the
//! block means, before and after one and two rounds of neighbour averaging) and `accuracy.png`.

use std::time::Instant;

use rt_data::{Args, Rtd};
use rt_nn::{argmax_rows, cosine_schedule, sub, Adam, Graph, Linear, Var};
use rt_plot::{Canvas, LinePlot, Rgb};
use rt_tensor::{BinOp, Device, Indices, Rng, Shape, Tensor};

/// A planted-partition graph: nodes in contiguous blocks of equal size, every edge stored in both
/// directions as parallel source and destination lists, and noisy features per node.
struct Sbm {
    nodes: usize,
    communities: usize,
    feature_dim: usize,
    /// The block of each node.
    labels: Vec<i32>,
    src: Vec<i32>,
    dst: Vec<i32>,
    /// 1 / in-degree of each node (1 for a node without edges).
    inv_degree: Vec<f32>,
    /// Row-major [nodes, feature_dim].
    features: Vec<f32>,
    /// The nodes used for training; the rest are the test set.
    train: Vec<i32>,
}

impl Sbm {
    fn generate(nodes: usize, communities: usize, degree: usize, mix: f32, feature_dim: usize, noise: f32, rng: &mut Rng) -> Sbm {
        let block = nodes / communities;
        let nodes = block * communities;
        let mut labels: Vec<i32> = Vec::with_capacity(nodes);
        for i in 0..nodes {
            labels.push((i / block) as i32);
        }
        // Undirected edges: a random node, then a partner in its own block or, with probability `mix`,
        // in another one. A repeated pair is a double edge, which is harmless.
        let count = nodes * degree / 2;
        let mut src: Vec<i32> = Vec::with_capacity(2 * count);
        let mut dst: Vec<i32> = Vec::with_capacity(2 * count);
        let mut made = 0;
        while made < count {
            let u = rng.below(nodes);
            let own = u / block;
            let other = if rng.uniform() < mix { (own + 1 + rng.below(communities - 1)) % communities } else { own };
            let v = other * block + rng.below(block);
            if v == u {
                continue;
            }
            src.push(u as i32);
            dst.push(v as i32);
            src.push(v as i32);
            dst.push(u as i32);
            made += 1;
        }
        let mut degree_of = vec![0usize; nodes];
        for &d in dst.iter() {
            degree_of[d as usize] += 1;
        }
        let inv_degree: Vec<f32> = degree_of.iter().map(|&d| 1.0 / d.max(1) as f32).collect();
        // Features: the block's mean vector plus noise.
        let mut means = vec![0.0f32; communities * feature_dim];
        rng.fill_normal(&mut means, 0.0, 1.0);
        let mut features = vec![0.0f32; nodes * feature_dim];
        rng.fill_normal(&mut features, 0.0, noise);
        for i in 0..nodes {
            let c = labels[i] as usize;
            for f in 0..feature_dim {
                features[i * feature_dim + f] += means[c * feature_dim + f];
            }
        }
        // A random half of the nodes for training.
        let mut order: Vec<usize> = (0..nodes).collect();
        rng.shuffle(&mut order);
        let train: Vec<i32> = order[..nodes / 2].iter().map(|&i| i as i32).collect();
        Sbm { nodes, communities, feature_dim, labels, src, dst, inv_degree, features, train }
    }

    /// `values` ([nodes, feature_dim]) averaged over each node's neighbours, computed on the host: what one
    /// round of message passing sees. Applied to its own result, it gives the view of the next round.
    fn neighbour_means(&self, values: &[f32]) -> Vec<f32> {
        let f = self.feature_dim;
        let mut out = vec![0.0f32; self.nodes * f];
        for e in 0..self.src.len() {
            let (s, d) = (self.src[e] as usize, self.dst[e] as usize);
            for k in 0..f {
                out[d * f + k] += values[s * f + k];
            }
        }
        for i in 0..self.nodes {
            for k in 0..f {
                out[i * f + k] *= self.inv_degree[i];
            }
        }
        out
    }

    /// The nodes that are not in `train`.
    fn test_nodes(&self) -> Vec<usize> {
        let mut in_train = vec![false; self.nodes];
        for &i in self.train.iter() {
            in_train[i as usize] = true;
        }
        (0..self.nodes).filter(|&i| !in_train[i]).collect()
    }

    /// Writes the graph as RTD files, for the PyTorch twin.
    fn save(&self, dir: &str) -> Result<(), String> {
        write(dir, "src.rtd", Rtd::from_i32(&[self.src.len()], &self.src))?;
        write(dir, "dst.rtd", Rtd::from_i32(&[self.dst.len()], &self.dst))?;
        write(dir, "features.rtd", Rtd::from_f32(&[self.nodes, self.feature_dim], &self.features))?;
        write(dir, "labels.rtd", Rtd::from_i32(&[self.nodes], &self.labels))?;
        write(dir, "train.rtd", Rtd::from_i32(&[self.train.len()], &self.train))
    }
}

fn write(dir: &str, name: &str, rtd: Rtd) -> Result<(), String> {
    let path = format!("{}/{}", dir, name);
    match rtd.save(&path) {
        Ok(()) => Ok(()),
        Err(_) => Err(format!("can't write {}", path)),
    }
}

/// One GraphSAGE-mean layer: W_self h_i + W_neigh mean_{j -> i} h_j + b. The mean over the neighbours
/// is a gather of the sources' rows along the edges, a `scatter_add` at the destinations, and a scale
/// by 1 / in-degree.
struct SageLayer {
    self_w: Linear,
    neigh_w: Linear,
}

impl SageLayer {
    fn new(g: &mut Graph, name: &str, in_dim: usize, out_dim: usize, rng: &mut Rng) -> SageLayer {
        SageLayer { self_w: Linear::new(g, &sub(name, "self_w"), in_dim, out_dim, true, rng), neigh_w: Linear::new(g, &sub(name, "neigh_w"), in_dim, out_dim, false, rng) }
    }

    /// `h` is [nodes, in_dim]; `inv_degree` is the [nodes] input of 1 / in-degree.
    fn forward(&self, g: &mut Graph, h: Var, graph: &Sbm, inv_degree: Var) -> Var {
        let messages = g.gather(h, Indices::new(graph.src.clone(), g.device));
        let summed = g.scatter_add(messages, Indices::new(graph.dst.clone(), g.device), graph.nodes);
        let mean = g.bcast_col(BinOp::Mul, summed, inv_degree);
        let from_self = self.self_w.forward(g, h);
        let from_neighbours = self.neigh_w.forward(g, mean);
        g.add(from_self, from_neighbours)
    }
}

/// Two message-passing layers with a ReLU between them: features -> hidden -> one logit per block.
struct Gnn {
    layer1: SageLayer,
    layer2: SageLayer,
}

impl Gnn {
    fn new(g: &mut Graph, features: usize, hidden: usize, communities: usize, rng: &mut Rng) -> Gnn {
        Gnn { layer1: SageLayer::new(g, "layer1", features, hidden, rng), layer2: SageLayer::new(g, "layer2", hidden, communities, rng) }
    }

    fn forward(&self, g: &mut Graph, x: Var, graph: &Sbm, inv_degree: Var) -> Var {
        let h = self.layer1.forward(g, x, graph, inv_degree);
        let h = g.relu(h);
        self.layer2.forward(g, h, graph, inv_degree)
    }
}

/// The same depth and width without the graph: a perceptron on each node's own features.
struct Baseline {
    first: Linear,
    out: Linear,
}

impl Baseline {
    fn new(g: &mut Graph, features: usize, hidden: usize, communities: usize, rng: &mut Rng) -> Baseline {
        Baseline { first: Linear::new(g, "first", features, hidden, true, rng), out: Linear::new(g, "out", hidden, communities, true, rng) }
    }

    fn forward(&self, g: &mut Graph, x: Var) -> Var {
        let h = self.first.forward(g, x);
        let h = g.relu(h);
        self.out.forward(g, h)
    }
}

/// The fraction of the training nodes and of the test nodes whose predicted block is right.
fn accuracies(predicted: &[usize], graph: &Sbm, test: &[usize]) -> (f32, f32) {
    let mut right_train = 0usize;
    for &i in graph.train.iter() {
        if predicted[i as usize] as i32 == graph.labels[i as usize] {
            right_train += 1;
        }
    }
    let mut right_test = 0usize;
    for &i in test.iter() {
        if predicted[i] as i32 == graph.labels[i] {
            right_test += 1;
        }
    }
    (right_train as f32 / graph.train.len() as f32, right_test as f32 / test.len() as f32)
}

/// The curves of one training run.
struct Run {
    losses: Vec<f32>,
    train_accuracies: Vec<f32>,
    test_accuracies: Vec<f32>,
    seconds: f64,
}

/// Trains the model behind `forward` (which maps the [nodes, features] input to [nodes, communities]
/// logits) for `epochs` full-batch steps on the training nodes, measuring both accuracies after each.
fn train(g: &mut Graph, forward: &dyn Fn(&mut Graph, Var) -> Var, graph: &Sbm, epochs: usize, peak_lr: f32, device: Device, name: &str) -> Run {
    let mut adam = Adam::new(g, peak_lr, 0.9, 0.999, 1e-8, 0.0);
    let test = graph.test_nodes();
    let train_labels: Vec<i32> = graph.train.iter().map(|&i| graph.labels[i as usize]).collect();
    let warmup = (epochs / 20).max(10);
    let mut run = Run { losses: Vec::with_capacity(epochs), train_accuracies: Vec::with_capacity(epochs), test_accuracies: Vec::with_capacity(epochs), seconds: 0.0 };
    let started = Instant::now();
    for epoch in 0..epochs {
        let x = g.input(Tensor::from_slice(Shape::d2(graph.nodes, graph.feature_dim), &graph.features, device));
        let logits = forward(g, x);
        let train_logits = g.gather(logits, Indices::new(graph.train.clone(), device));
        let loss = g.cross_entropy(train_logits, &train_labels);
        let loss_value = g.value(loss).to_vec()[0];
        let predicted = argmax_rows(&g.value(logits).to_vec(), graph.communities);
        let (train_accuracy, test_accuracy) = accuracies(&predicted, graph, &test);
        g.backward(loss);
        adam.step(g, cosine_schedule(epoch, epochs, warmup, peak_lr, 0.05));
        g.reset();
        run.losses.push(loss_value);
        run.train_accuracies.push(train_accuracy);
        run.test_accuracies.push(test_accuracy);
        if (epoch + 1) % 20 == 0 || epoch + 1 == epochs {
            println!(
                "{} epoch {:>4}/{} loss {:.4} train acc {:.2}% test acc {:.2}% {:.1} s",
                name,
                epoch + 1,
                epochs,
                loss_value,
                100.0 * train_accuracy,
                100.0 * test_accuracy,
                started.elapsed().as_secs_f64()
            );
        }
    }
    if device == Device::Cuda {
        rt_tensor::cuda_sync();
    }
    run.seconds = started.elapsed().as_secs_f64();
    run
}

/// One forward pass without training: the accuracies of the model as it is.
fn evaluate(g: &mut Graph, forward: &dyn Fn(&mut Graph, Var) -> Var, graph: &Sbm, device: Device) -> (f32, f32) {
    let test = graph.test_nodes();
    let x = g.input(Tensor::from_slice(Shape::d2(graph.nodes, graph.feature_dim), &graph.features, device));
    let logits = forward(g, x);
    let predicted = argmax_rows(&g.value(logits).to_vec(), graph.communities);
    g.reset();
    accuracies(&predicted, graph, &test)
}

/// The unit vector that a symmetric f x f `matrix` stretches most, kept orthogonal to `except` if given:
/// power iteration from a fixed start.
fn leading_direction(matrix: &[f32], f: usize, except: Option<&[f32]>) -> Vec<f32> {
    let mut x: Vec<f32> = Vec::with_capacity(f);
    for i in 0..f {
        x.push(1.0 + 0.1 * i as f32);
    }
    for _ in 0..200 {
        let mut y = vec![0.0f32; f];
        for a in 0..f {
            for b in 0..f {
                y[a] += matrix[a * f + b] * x[b];
            }
        }
        if let Some(e) = except {
            let mut dot = 0.0f32;
            for i in 0..f {
                dot += y[i] * e[i];
            }
            for i in 0..f {
                y[i] -= dot * e[i];
            }
        }
        let mut norm = 0.0f32;
        for i in 0..f {
            norm += y[i] * y[i];
        }
        let norm = norm.sqrt();
        if norm < 1e-12 {
            return y;
        }
        for i in 0..f {
            x[i] = y[i] / norm;
        }
    }
    x
}

/// The two directions along which the blocks' mean features differ most: the leading eigenvectors of the
/// scatter matrix of the per-block means. Projected onto them, the blocks are as far apart as any plane
/// can show them; the plane is fixed by the data, not by any model.
fn block_plane(graph: &Sbm) -> (Vec<f32>, Vec<f32>) {
    let f = graph.feature_dim;
    let k = graph.communities;
    let mut means = vec![0.0f32; k * f];
    let mut counts = vec![0usize; k];
    for i in 0..graph.nodes {
        let c = graph.labels[i] as usize;
        counts[c] += 1;
        for d in 0..f {
            means[c * f + d] += graph.features[i * f + d];
        }
    }
    let mut grand = vec![0.0f32; f];
    for c in 0..k {
        for d in 0..f {
            means[c * f + d] /= counts[c].max(1) as f32;
            grand[d] += means[c * f + d] / k as f32;
        }
    }
    let mut scatter = vec![0.0f32; f * f];
    for c in 0..k {
        for a in 0..f {
            let da = means[c * f + a] - grand[a];
            for b in 0..f {
                scatter[a * f + b] += da * (means[c * f + b] - grand[b]);
            }
        }
    }
    let u = leading_direction(&scatter, f, None);
    let v = leading_direction(&scatter, f, Some(&u));
    (u, v)
}

/// Each row of `points` ([nodes, f]) as its coordinates along `u` and `v`: [nodes, 2].
fn project(points: &[f32], f: usize, u: &[f32], v: &[f32]) -> Vec<f32> {
    let n = points.len() / f;
    let mut out = Vec::with_capacity(2 * n);
    for i in 0..n {
        let mut x = 0.0f32;
        let mut y = 0.0f32;
        for d in 0..f {
            x += points[i * f + d] * u[d];
            y += points[i * f + d] * v[d];
        }
        out.push(x);
        out.push(y);
    }
    out
}

/// A scatter plot of projected points ([nodes, 2]), one color per block.
fn feature_panel(title: &str, xy: &[f32], graph: &Sbm) -> Canvas {
    let mut plot = LinePlot::new(420, 420);
    plot.set_title(title).set_labels("block direction 1", "block direction 2");
    for c in 0..graph.communities {
        let mut xs: Vec<f32> = Vec::new();
        let mut ys: Vec<f32> = Vec::new();
        for i in 0..graph.nodes {
            if graph.labels[i] as usize == c {
                xs.push(xy[2 * i]);
                ys.push(xy[2 * i + 1]);
            }
        }
        plot.add_scatter(&xs, &ys, Rgb::cycle(c), ""); // one color per block; no legend, the colors say it
    }
    plot.render()
}

fn main() -> u8 {
    let args = Args::from_env();
    let out_dir = args.text("out", "outputs/sbm_gnn");
    let device = match Device::parse(&args.text("device", "cuda")) {
        Some(d) => d,
        None => {
            eprintln!("--device must be cpu or cuda");
            return 2;
        }
    };
    let nodes = args.usize("nodes", 2000);
    let communities = args.usize("communities", 5);
    let degree = args.usize("degree", 10);
    let mix = args.f32("mix", 0.15);
    let feature_dim = args.usize("features", 16);
    let noise = args.f32("noise", 3.0);
    let hidden = args.usize("hidden", 64);
    let epochs = args.usize("epochs", 200);
    let peak_lr = args.f32("lr", 1e-2);
    let seed = args.usize("seed", 1) as u64;
    let save_path = args.text("save", "");
    let load_path = args.text("load", "");
    if communities < 2 || nodes < 2 * communities || feature_dim < 2 || degree == 0 || hidden == 0 {
        eprintln!("--communities must be at least 2, --nodes at least twice that, --features at least 2, --degree and --hidden positive");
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

    let mut rng = Rng::new(seed);
    let graph = Sbm::generate(nodes, communities, degree, mix, feature_dim, noise, &mut rng);
    println!(
        "graph: {} nodes in {} blocks, {} directed edges (mean degree {:.1}), {:.0}% of them between blocks; {}-d features with noise {}; {} training nodes on {:?}",
        graph.nodes,
        communities,
        graph.src.len(),
        graph.src.len() as f32 / graph.nodes as f32,
        100.0 * mix,
        feature_dim,
        noise,
        graph.train.len(),
        device
    );
    if let Err(message) = graph.save(&out_dir) {
        eprintln!("{}", message);
        return 1;
    }

    // What message passing does to the features: every node projected onto the plane in which the
    // blocks' means differ most, before any averaging, after one round over the neighbours (what the
    // first layer sees) and after two (the second layer's neighbour term).
    {
        let (u, v) = block_plane(&graph);
        let once = graph.neighbour_means(&graph.features);
        let twice = graph.neighbour_means(&once);
        let panels = [
            feature_panel("node features: what the perceptron sees", &project(&graph.features, feature_dim, &u, &v), &graph),
            feature_panel("after one round of averaging over the neighbours", &project(&once, feature_dim, &u, &v), &graph),
            feature_panel("after two rounds", &project(&twice, feature_dim, &u, &v), &graph),
        ];
        let gap = 12usize;
        let mut figure = Canvas::new(3 * panels[0].width + 2 * gap, panels[0].height, Rgb::WHITE);
        for (i, panel) in panels.iter().enumerate() {
            figure.blit((i * (panel.width + gap)) as i64, 0, panel);
        }
        if figure.save(&format!("{}/features.png", out_dir)).is_err() {
            eprintln!("can't write the feature plot");
        }
    }

    let mut g = Graph::new(device);
    let model = Gnn::new(&mut g, feature_dim, hidden, communities, &mut rng);
    println!("gnn: two GraphSAGE-mean layers, hidden {}, {} parameters", hidden, g.parameter_values());
    if !load_path.is_empty() {
        match rt_nn::checkpoint::load(&mut g, &load_path) {
            Ok(()) => println!("loaded the parameters from {}", load_path),
            Err(message) => {
                eprintln!("{}", message);
                return 1;
            }
        }
    }
    let forward = |g: &mut Graph, x: Var| -> Var {
        let inv_degree = g.input(Tensor::from_slice(Shape::d1(graph.nodes), &graph.inv_degree, device));
        model.forward(g, x, &graph, inv_degree)
    };
    let gnn = train(&mut g, &forward, &graph, epochs, peak_lr, device, "gnn");
    let (final_train, final_test) = if epochs == 0 {
        let (train_accuracy, test_accuracy) = evaluate(&mut g, &forward, &graph, device);
        println!("gnn train acc {:.2}% test acc {:.2}%", 100.0 * train_accuracy, 100.0 * test_accuracy);
        (train_accuracy, test_accuracy)
    } else {
        (gnn.train_accuracies[epochs - 1], gnn.test_accuracies[epochs - 1])
    };

    // The same features without the graph.
    let mut g2 = Graph::new(device);
    let baseline = Baseline::new(&mut g2, feature_dim, hidden, communities, &mut rng);
    let baseline_forward = |g: &mut Graph, x: Var| -> Var { baseline.forward(g, x) };
    let mlp = train(&mut g2, &baseline_forward, &graph, epochs, peak_lr, device, "mlp");
    if epochs > 0 {
        println!(
            "test accuracy after {} epochs: gnn {:.2}%, mlp on the features alone {:.2}%",
            epochs,
            100.0 * final_test,
            100.0 * mlp.test_accuracies[epochs - 1]
        );
        let xs: Vec<f32> = (1..=epochs).map(|e| e as f32).collect();
        let mut plot = LinePlot::new(900, 500);
        plot.set_title("sbm_gnn: accuracy per epoch").set_labels("epoch", "accuracy");
        plot.add_series(&xs, &gnn.test_accuracies, Rgb::cycle(0), "gnn, test");
        plot.add_series(&xs, &gnn.train_accuracies, Rgb::cycle(2), "gnn, train");
        plot.add_series(&xs, &mlp.test_accuracies, Rgb::cycle(1), "mlp without the graph, test");
        if plot.render().save(&format!("{}/accuracy.png", out_dir)).is_err() {
            eprintln!("can't write the accuracy plot");
        }
        let mut plot = LinePlot::new(900, 500);
        plot.set_title("sbm_gnn: training loss").set_labels("epoch", "cross-entropy").set_log_y(true);
        plot.add_series(&xs, &gnn.losses, Rgb::cycle(0), "gnn");
        plot.add_series(&xs, &mlp.losses, Rgb::cycle(1), "mlp without the graph");
        if plot.render().save(&format!("{}/loss.png", out_dir)).is_err() {
            eprintln!("can't write the loss plot");
        }
    }
    // After training, the parameters go to --save or OUT/model.rtdb; a run without training writes
    // nothing unless --save asks for it.
    if epochs > 0 || !save_path.is_empty() {
        let checkpoint = if save_path.is_empty() { format!("{}/model.rtdb", out_dir) } else { save_path.clone() };
        match rt_nn::checkpoint::save(&g, &checkpoint) {
            Ok(()) => println!("saved the parameters to {}", checkpoint),
            Err(message) => eprintln!("{}", message),
        }
    }
    let peak_mib = if device == Device::Cuda { rt_tensor::cuda_bytes_peak() as f64 / 1048576.0 } else { 0.0 };
    // Throughput counts the edge messages of both layers, forward only.
    let messages = (epochs * graph.src.len() * 2) as f64;
    println!(
        "summary example=sbm_gnn device={:?} seconds={:.1} throughput={:.0} unit=edges/s peak_mib={:.0} metric=test_accuracy value={:.4}",
        device,
        gnn.seconds,
        if epochs == 0 { 0.0 } else { messages / gnn.seconds },
        peak_mib,
        final_test
    );
    let _ = final_train;
    0
}
