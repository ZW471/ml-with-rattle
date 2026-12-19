//! Saving and loading a graph's parameters as one RTD tensor: the values of every parameter, in the
//! order they were created. Loading needs the same architecture, built in the same order.

use rt_data::Rtd;
use rt_tensor::Tensor;

use crate::graph::Graph;

/// Writes every parameter of `g` to `path`.
pub fn save(g: &Graph, path: &str) -> Result<(), String> {
    let mut values: Vec<f32> = Vec::with_capacity(g.parameter_values());
    for p in g.params() {
        values.extend_from_slice(&g.value(p).to_vec());
    }
    match Rtd::from_f32(&[values.len()], &values).save(path) {
        Ok(()) => Ok(()),
        Err(_) => Err(format!("can't write {}", path)),
    }
}

/// Replaces every parameter of `g` with the values saved at `path`.
pub fn load(g: &mut Graph, path: &str) -> Result<(), String> {
    let rtd = Rtd::load(path)?;
    let values = rtd.to_f32();
    if values.len() != g.parameter_values() {
        return Err(format!("{} holds {} values, but the model has {} parameters", path, values.len(), g.parameter_values()));
    }
    let mut start = 0;
    for p in g.params() {
        let shape = g.shape(p);
        let n = shape.numel();
        g.set_value(p, Tensor::from_vec(shape, values[start..start + n].to_vec()));
        start += n;
    }
    Ok(())
}
