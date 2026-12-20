//! A ViT that predicts the flow-matching velocity field for MNIST, conditioned on the digit class and
//! the time through adaLN-Zero modulation (as in DiT).

use rt_nn::{sub, Attention, Embedding, Graph, GluMlp, LayerNorm, Linear, Mlp, Var};
use rt_tensor::{BinOp, Rng, Shape, Tensor};

pub struct Config {
    pub image: usize,
    pub channels: usize,
    pub patch: usize,
    pub dim: usize,
    pub depth: usize,
    pub heads: usize,
    pub mlp_hidden: usize,
    pub classes: usize,
    pub time_features: usize,
}

impl Config {
    pub fn tokens(&self) -> usize {
        (self.image / self.patch) * (self.image / self.patch)
    }

    pub fn patch_dim(&self) -> usize {
        self.channels * self.patch * self.patch
    }

    /// The class index that stands for "no label", for classifier-free guidance.
    pub fn null_class(&self) -> i32 {
        self.classes as i32
    }
}

/// The adaLN-Zero conditioning of a block: one zero-initialized Linear maps the condition
/// [batch, dim] to `count` modulation vectors side by side, [batch, count * dim] (shift, scale and gate
/// for each branch), which `Graph::modulate` and `Graph::gate` read at their column offsets. Zero
/// initialization makes every block start as the identity.
struct AdaLn {
    proj: Linear,
}

impl AdaLn {
    fn new(g: &mut Graph, name: &str, dim: usize, count: usize) -> AdaLn {
        AdaLn { proj: Linear::zeros(g, &sub(name, "proj"), dim, count * dim, true) }
    }

    fn forward(&self, g: &mut Graph, cond: Var) -> Var {
        self.proj.forward(g, cond)
    }
}

struct Block {
    norm1: LayerNorm,
    attention: Attention,
    norm2: LayerNorm,
    mlp: GluMlp,
    /// shift1, scale1, gate1, shift2, scale2, gate2, each `dim` wide.
    adaln: AdaLn,
    dim: usize,
}

impl Block {
    fn new(g: &mut Graph, name: &str, cfg: &Config, rng: &mut Rng) -> Block {
        Block {
            norm1: LayerNorm::new(g, &sub(name, "norm1"), cfg.dim, false),
            attention: Attention::new(g, &sub(name, "attention"), cfg.dim, cfg.heads, rng),
            norm2: LayerNorm::new(g, &sub(name, "norm2"), cfg.dim, false),
            mlp: GluMlp::new(g, &sub(name, "mlp"), cfg.dim, cfg.mlp_hidden, rng),
            adaln: AdaLn::new(g, &sub(name, "adaln"), cfg.dim, 6),
            dim: cfg.dim,
        }
    }

    fn forward(&self, g: &mut Graph, h: Var, cond: Var) -> Var {
        let d = self.dim;
        let m = self.adaln.forward(g, cond);
        let normed = self.norm1.forward(g, h);
        let modulated = g.modulate(normed, m, 0, d);
        let attended = self.attention.forward(g, modulated);
        let gated = g.gate(attended, m, 2 * d);
        let h = g.add(h, gated);

        let normed = self.norm2.forward(g, h);
        let modulated = g.modulate(normed, m, 3 * d, 4 * d);
        let fed = self.mlp.forward(g, modulated);
        let gated = g.gate(fed, m, 5 * d);
        g.add(h, gated)
    }
}

pub struct FlowVit {
    pub cfg: Config,
    patch_embed: Linear,
    /// Learned positional embedding, flattened to [tokens * dim].
    position: Var,
    time_mlp: Mlp,
    class_embed: Embedding,
    blocks: Vec<Block>,
    norm_out: LayerNorm,
    mod_out: AdaLn,
    out: Linear,
}

impl FlowVit {
    pub fn new(g: &mut Graph, cfg: Config, rng: &mut Rng) -> FlowVit {
        let tokens = cfg.tokens();
        let patch_embed = Linear::new(g, "patch_embed", cfg.patch_dim(), cfg.dim, true, rng);
        let position = g.param("position", Tensor::randn(Shape::d1(tokens * cfg.dim), 0.02, rng, g.device));
        let time_mlp = Mlp::new(g, "time_mlp", cfg.time_features, cfg.dim, cfg.dim, rng);
        let class_embed = Embedding::new(g, "class_embed", cfg.classes + 1, cfg.dim, 0.02, rng);
        let mut blocks = Vec::with_capacity(cfg.depth);
        for i in 0..cfg.depth {
            blocks.push(Block::new(g, &format!("blocks.{}", i), &cfg, rng));
        }
        let norm_out = LayerNorm::new(g, "norm_out", cfg.dim, false);
        let mod_out = AdaLn::new(g, "mod_out", cfg.dim, 2);
        let out = Linear::zeros(g, "out", cfg.dim, cfg.patch_dim(), true);
        FlowVit { cfg, patch_embed, position, time_mlp, class_embed, blocks, norm_out, mod_out, out }
    }

    /// The velocity field for images `x` [batch, channels, image, image] at times with sinusoidal
    /// features `time_feats` [batch, time_features], for the given class labels (or the null class).
    pub fn forward(&self, g: &mut Graph, x: Var, time_feats: Var, labels: &[i32]) -> Var {
        let cfg = &self.cfg;
        let batch = g.shape(x).dim(0);
        assert!(labels.len() == batch, "one label per image");
        let tokens = cfg.tokens();

        // Tokens.
        let patches = g.patchify(x, cfg.patch);
        let embedded = self.patch_embed.forward(g, patches);
        let flat = g.reshape(embedded, Shape::d2(batch, tokens * cfg.dim));
        let positioned = g.bcast_row(BinOp::Add, flat, self.position);
        let mut h = g.reshape(positioned, Shape::d3(batch, tokens, cfg.dim));

        // Condition: time and class.
        let t_emb = self.time_mlp.forward(g, time_feats);
        let y_emb = self.class_embed.forward(g, labels);
        let summed = g.add(t_emb, y_emb);
        let cond = g.silu(summed);

        for block in self.blocks.iter() {
            h = block.forward(g, h, cond);
        }
        let normed = self.norm_out.forward(g, h);
        let m = self.mod_out.forward(g, cond);
        let modulated = g.modulate(normed, m, 0, cfg.dim);
        let out = self.out.forward(g, modulated);
        g.unpatchify(out, cfg.channels, cfg.image, cfg.image, cfg.patch)
    }
}

/// Sinusoidal features of times in [0, 1]: `count / 2` frequencies, sines then cosines.
pub fn time_features(times: &[f32], count: usize) -> Vec<f32> {
    let half = count / 2;
    let mut out = Vec::with_capacity(times.len() * count);
    for &t in times {
        let scaled = t * 1000.0;
        for i in 0..half {
            let freq = (-(10000.0f32).ln() * i as f32 / half as f32).exp();
            out.push((scaled * freq).sin());
        }
        for i in 0..half {
            let freq = (-(10000.0f32).ln() * i as f32 / half as f32).exp();
            out.push((scaled * freq).cos());
        }
    }
    out
}
