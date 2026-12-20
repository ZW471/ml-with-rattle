//! rt_nn: a simplified torch.nn on top of rt_tensor. Reverse-mode autograd over an arena graph,
//! layers (Linear, LayerNorm, Embedding, Attention, GLU MLP), and the Adam optimizer.
//!
//! ```
//! let mut g = Graph::new(Device::Cuda);
//! let layer = Linear::new(&mut g, "out", 784, 10, true, &mut rng);
//! let mut adam = Adam::new(&g, 1e-3, 0.9, 0.999, 1e-8, 0.01);
//! loop {
//!     let x = g.input(batch_images);
//!     let y = g.input(batch_targets);
//!     let loss = g.mse(layer.forward(&mut g, x), y);
//!     g.backward(loss);
//!     adam.step(&mut g, 1e-3);
//!     g.reset();
//! }
//! ```

pub mod checkpoint;
pub mod graph;
pub mod layers;
pub mod optim;

pub use graph::{Graph, Var};
pub use layers::{argmax_rows, sub, Attention, Embedding, GluMlp, LayerNorm, Linear, Mlp};
pub use optim::{cosine_schedule, Adam};

#[cfg(test)]
mod tests;
