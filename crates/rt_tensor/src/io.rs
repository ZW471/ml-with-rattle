//! Tensors to and from RTD files: `Tensor::save` and `Tensor::load` do for one tensor what
//! `torch.save` and `torch.load` do, and `to_rtd` and `from_rtd` convert in memory. Several named
//! tensors go in an `rt_data::Bundle`; a model's parameters go through `rt_nn::checkpoint`.

use rt_data::Rtd;

use crate::{Device, Shape, Tensor};

impl Tensor {
    /// The tensor as an f32 RTD record with its shape; a CUDA tensor is copied to the host first.
    pub fn to_rtd(&self) -> Rtd {
        Rtd::from_f32(&self.shape.to_vec(), &self.to_vec())
    }

    /// A tensor on `device` with the record's shape and values; u8 and i32 records are converted to
    /// f32. Fails if the record has no dimensions or more than four.
    pub fn from_rtd(rtd: &Rtd, device: Device) -> Result<Tensor, String> {
        if rtd.dims.is_empty() || rtd.dims.len() > 4 {
            return Err(format!("a tensor has one to four dimensions, but the record has {}", rtd.dims.len()));
        }
        Ok(Tensor::from_slice(Shape::new(&rtd.dims), &rtd.to_f32(), device))
    }

    /// Writes the tensor to `path` as an RTD file.
    pub fn save(&self, path: &str) -> Result<(), String> {
        match self.to_rtd().save(path) {
            Ok(()) => Ok(()),
            Err(_) => Err(format!("can't write {}", path)),
        }
    }

    /// Reads an RTD file into a tensor on `device`.
    pub fn load(path: &str, device: Device) -> Result<Tensor, String> {
        let rtd = Rtd::load(path)?;
        Tensor::from_rtd(&rtd, device)
    }
}
