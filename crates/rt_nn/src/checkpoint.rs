//! Saving and loading a graph's parameters, the way `torch.save(model.state_dict())` and
//! `load_state_dict` work. `save` writes an RTD bundle (`rt_data::Bundle`) with one record per
//! parameter, under the parameter's name (`first.weight`, `blocks.0.attention.qkv.bias`, ...), each with
//! its shape. `load` matches records to parameters by name and checks every shape before it writes
//! anything, so a model with other names or shapes is refused with a message that names the first
//! difference; the order the parameters were created in does not matter. Two older forms still load:
//! bundles whose records are called `param.0`, `param.1`, ... (matched by position), and the flat form
//! of every value in one 1-d f32 tensor, which `save_flat` still writes.
//! `scripts/torch/export_weights.py` converts a PyTorch twin's state_dict to and from these files.

use rt_data::{Bundle, Rtd};
use rt_tensor::Tensor;

use crate::graph::Graph;

/// The name of the record that held the parameter created `index`-th, in bundles written before
/// parameters had names.
pub fn record_name(index: usize) -> String {
    format!("param.{}", index)
}

/// Every parameter of `g` as a bundle of f32 records under the parameters' names, with their shapes,
/// in creation order.
pub fn to_bundle(g: &Graph) -> Bundle {
    let mut bundle = Bundle::new();
    let params = g.params();
    for &p in params.iter() {
        bundle.push(g.param_name(p), g.value(p).to_rtd());
    }
    bundle
}

/// Whether `bundle` is from before parameters had names: every record is `param.N` for its position.
fn is_positional(bundle: &Bundle) -> bool {
    let names = bundle.names();
    for i in 0..names.len() {
        if names[i].as_str() != record_name(i).as_str() {
            return false;
        }
    }
    true
}

/// Replaces every parameter of `g` with the records of `bundle`, matched by name (or by position for
/// an older positional bundle), each with the parameter's shape. A refused bundle changes nothing.
pub fn from_bundle(g: &mut Graph, bundle: &Bundle) -> Result<(), String> {
    let params = g.params();
    if bundle.len() != params.len() {
        return Err(format!("the bundle holds {} tensors, but the model has {} parameters", bundle.len(), params.len()));
    }
    let positional = is_positional(bundle);
    // Check every record before writing any, so a refused bundle leaves the graph as it was.
    for (i, &p) in params.iter().enumerate() {
        let name = if positional { record_name(i) } else { String::from(g.param_name(p)) };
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
        let name = if positional { record_name(i) } else { String::from(g.param_name(p)) };
        if let Some(rtd) = bundle.get(&name) {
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
/// order: the oldest format, without names or shapes.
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

/// Replaces every parameter of `g` with the values saved at `path`, in any of the formats.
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
