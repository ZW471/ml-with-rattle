//! Saving and loading a graph's parameters, the way `torch.save(model.state_dict())` and
//! `load_state_dict` work. `save` writes an RTD bundle (`rt_data::Bundle`) with one record per
//! parameter, named `param.0`, `param.1`, ... in creation order, each with its shape; `load` checks
//! the count and every shape, so a model built with another architecture is refused with a message
//! that names the first parameter that differs. The graph has no parameter names, so the order of
//! creation identifies a parameter: build the model the same way before loading. `load` also reads
//! the older flat form (every value in one 1-d f32 tensor), which `save_flat` still writes.
//! `scripts/torch/export_weights.py` converts a PyTorch twin's state_dict to and from these files.

use rt_data::{Bundle, Rtd};
use rt_tensor::Tensor;

use crate::graph::Graph;

/// The name of the record that holds the parameter created `index`-th.
pub fn record_name(index: usize) -> String {
    format!("param.{}", index)
}

/// Every parameter of `g` as a bundle of named f32 records with their shapes, in creation order.
pub fn to_bundle(g: &Graph) -> Bundle {
    let mut bundle = Bundle::new();
    let params = g.params();
    for (i, &p) in params.iter().enumerate() {
        bundle.push(&record_name(i), g.value(p).to_rtd());
    }
    bundle
}

/// Replaces every parameter of `g` with the records of `bundle`: one per parameter, named as
/// `to_bundle` names them, each with the parameter's shape. A refused bundle changes nothing.
pub fn from_bundle(g: &mut Graph, bundle: &Bundle) -> Result<(), String> {
    let params = g.params();
    if bundle.len() != params.len() {
        return Err(format!("the bundle holds {} tensors, but the model has {} parameters", bundle.len(), params.len()));
    }
    // Check every record before writing any, so a refused bundle leaves the graph as it was.
    for (i, &p) in params.iter().enumerate() {
        let name = record_name(i);
        let rtd = match bundle.get(&name) {
            Some(r) => r,
            None => return Err(format!("the bundle has no record {}", name)),
        };
        let shape = g.shape(p);
        if rtd.dims != shape.to_vec() {
            return Err(format!("{} has shape {:?} in the bundle, but the parameter's shape is {:?}", name, rtd.dims, shape.to_vec()));
        }
    }
    for (i, &p) in params.iter().enumerate() {
        if let Some(rtd) = bundle.get(&record_name(i)) {
            let shape = g.shape(p);
            g.set_value(p, Tensor::from_vec(shape, rtd.to_f32()));
        }
    }
    Ok(())
}

/// Writes every parameter of `g` to `path` as an RTD bundle.
pub fn save(g: &Graph, path: &str) -> Result<(), String> {
    match to_bundle(g).save(path) {
        Ok(()) => Ok(()),
        Err(_) => Err(format!("can't write {}", path)),
    }
}

/// Writes every parameter of `g` to `path` as one 1-d f32 RTD tensor of all their values, in creation
/// order: the older format, without shapes.
pub fn save_flat(g: &Graph, path: &str) -> Result<(), String> {
    let mut values: Vec<f32> = Vec::with_capacity(g.parameter_values());
    for p in g.params() {
        values.extend_from_slice(&g.value(p).to_vec());
    }
    match Rtd::from_f32(&[values.len()], &values).save(path) {
        Ok(()) => Ok(()),
        Err(_) => Err(format!("can't write {}", path)),
    }
}

/// Replaces every parameter of `g` with the values saved at `path`, in either format.
pub fn load(g: &mut Graph, path: &str) -> Result<(), String> {
    let bytes = match std::fs::read(path) {
        Ok(b) => b,
        Err(_) => return Err(format!("can't read {}", path)),
    };
    if Bundle::has_magic(&bytes) {
        let bundle = Bundle::decode(&bytes)?;
        return from_bundle(g, &bundle);
    }
    let rtd = Rtd::decode(&bytes)?;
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
