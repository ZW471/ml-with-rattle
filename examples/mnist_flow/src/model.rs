//! A ViT that predicts the flow-matching velocity field for MNIST, conditioned on the digit class and
//! the time through adaLN-Zero modulation (as in DiT).

use rt_nn::{Attention, Embedding, Graph, GluMlp, LayerNorm, Linear, Mlp, Var};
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

/// shift, scale and gate vectors for one branch, computed from the conditioning vector.
struct Modulation {
    shift: Linear,
    scale: Linear,
    gate: Linear,
}

impl Modulation {
    fn new(g: &mut Graph, dim: usize) -> Modulation {
        // Zero initialization: every block starts as the identity (adaLN-Zero).
        Modulation { shift: Linear::zeros(g, dim, dim, true), scale: Linear::zeros(g, dim, dim, true), gate: Linear::zeros(g, dim, dim, true) }
    }

    /// Applies (1 + scale) * normed + shift to tokens [batch, tokens, dim] from a condition [batch, dim].
    fn modulate(&self, g: &mut Graph, normed: Var, cond: Var) -> Var {
        let shift = self.shift.forward(g, cond);
        let scale = self.scale.forward(g, cond);
        let scale1 = g.add_scalar(scale, 1.0);
        let scaled = g.bcast_mid(BinOp::Mul, normed, scale1);
        g.bcast_mid(BinOp::Add, scaled, shift)
    }

    /// Scales a branch's output by its gate.
    fn gated(&self, g: &mut Graph, branch: Var, cond: Var) -> Var {
        let gate = self.gate.forward(g, cond);
        g.bcast_mid(BinOp::Mul, branch, gate)
    }
}

struct Block {
    norm1: LayerNorm,
    attention: Attention,
    mod1: Modulation,
    norm2: LayerNorm,
    mlp: GluMlp,
    mod2: Modulation,
}

impl Block {
    fn new(g: &mut Graph, cfg: &Config, rng: &mut Rng) -> Block {
        Block {
            norm1: LayerNorm::new(g, cfg.dim, false),
            attention: Attention::new(g, cfg.dim, cfg.heads, rng),
            mod1: Modulation::new(g, cfg.dim),
            norm2: LayerNorm::new(g, cfg.dim, false),
            mlp: GluMlp::new(g, cfg.dim, cfg.mlp_hidden, rng),
            mod2: Modulation::new(g, cfg.dim),
        }
    }

    fn forward(&self, g: &mut Graph, h: Var, cond: Var) -> Var {
        let normed = self.norm1.forward(g, h);
        let modulated = self.mod1.modulate(g, normed, cond);
        let attended = self.attention.forward(g, modulated);
        let gated = self.mod1.gated(g, attended, cond);
        let h = g.add(h, gated);

        let normed = self.norm2.forward(g, h);
        let modulated = self.mod2.modulate(g, normed, cond);
        let fed = self.mlp.forward(g, modulated);
        let gated = self.mod2.gated(g, fed, cond);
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
    mod_out: Modulation,
    out: Linear,
}

impl FlowVit {
    pub fn new(g: &mut Graph, cfg: Config, rng: &mut Rng) -> FlowVit {
        let tokens = cfg.tokens();
        let patch_embed = Linear::new(g, cfg.patch_dim(), cfg.dim, true, rng);
        let position = g.param(Tensor::randn(Shape::d1(tokens * cfg.dim), 0.02, rng, g.device));
        let time_mlp = Mlp::new(g, cfg.time_features, cfg.dim, cfg.dim, rng);
        let class_embed = Embedding::new(g, cfg.classes + 1, cfg.dim, 0.02, rng);
        let mut blocks = Vec::with_capacity(cfg.depth);
        for _ in 0..cfg.depth {
            blocks.push(Block::new(g, &cfg, rng));
        }
        let norm_out = LayerNorm::new(g, cfg.dim, false);
        let mod_out = Modulation::new(g, cfg.dim);
        let out = Linear::zeros(g, cfg.dim, cfg.patch_dim(), true);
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
        let modulated = self.mod_out.modulate(g, normed, cond);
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
