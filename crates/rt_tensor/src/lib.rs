//! rt_tensor: a compact f32 tensor library with a CPU backend (SIMD + threads) and a CUDA backend
//! (cuBLAS and fused kernels behind the C shim in cuda/rtcuda.cu).
//!
//! A `Tensor` is a row-major block of f32 values with up to four dimensions, on one `Device`. Every
//! operation in `ops` is out of place and has the same meaning on both devices, so the CPU code is the
//! reference for the CUDA code.

pub mod cpu;
mod cuda;
pub mod ops;
pub mod rng;
pub mod shape;

pub use ops::{BinOp, ReduceOp, UnOp};
pub use rng::Rng;
pub use shape::Shape;

#[cfg(test)]
mod tests;

/// Where a tensor's values live.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Device {
    Cpu,
    Cuda,
}

impl Device {
    /// Parses "cpu" or "cuda".
    pub fn parse(name: &str) -> Option<Device> {
        if name == "cpu" {
            Some(Device::Cpu)
        } else if name == "cuda" || name == "gpu" {
            Some(Device::Cuda)
        } else {
            None
        }
    }
}

/// Whether a CUDA device is present. Call `cuda_init` before using `Device::Cuda`.
pub fn cuda_available() -> bool {
    cuda::available()
}

/// Selects the CUDA device and creates the cuBLAS handle. Panics if it fails.
pub fn cuda_init(device: i32) {
    cuda::init(device);
}

/// Lets cuBLAS use TF32 tensor cores (faster, about 1e-3 relative error) when `enabled`.
pub fn cuda_set_tf32(enabled: bool) {
    cuda::set_tf32(enabled);
}

/// Waits for all CUDA work to finish, and panics on any asynchronous error.
pub fn cuda_sync() {
    cuda::sync();
}

/// Prints the per-kernel GPU-time profile collected so far when the environment has RTC_PROFILE=1, and
/// starts a new one. Does nothing otherwise.
pub fn cuda_profile_report() {
    if cuda_available() {
        cuda::profile_report();
    }
}

/// Device memory held by live tensors, in bytes.
pub fn cuda_bytes_in_use() -> usize {
    cuda::bytes_in_use()
}

/// The most device memory held by tensors at any one time, in bytes.
pub fn cuda_bytes_peak() -> usize {
    cuda::bytes_peak()
}

/// The values of a tensor: a Vec on the CPU, or a device buffer.
pub enum Storage {
    Cpu(Vec<f32>),
    Cuda(cuda::DevBuf),
}

/// A row-major f32 tensor on one device.
pub struct Tensor {
    pub shape: Shape,
    pub storage: Storage,
}

impl Tensor {
    /// A tensor of zeros.
    pub fn zeros(shape: Shape, device: Device) -> Tensor {
        let n = shape.numel();
        match device {
            Device::Cpu => Tensor { shape, storage: Storage::Cpu(vec![0.0f32; n]) },
            Device::Cuda => {
                let buf = cuda::DevBuf::alloc(n * 4);
                cuda::fill(buf.ptr, n, 0.0);
                Tensor { shape, storage: Storage::Cuda(buf) }
            }
        }
    }

    /// A tensor filled with `value`.
    pub fn full(shape: Shape, value: f32, device: Device) -> Tensor {
        let mut t = Tensor::zeros(shape, device);
        t.fill_(value);
        t
    }

    /// A CPU tensor that owns `data`.
    pub fn from_vec(shape: Shape, data: Vec<f32>) -> Tensor {
        assert!(data.len() == shape.numel(), "the data doesn't match the shape");
        Tensor { shape, storage: Storage::Cpu(data) }
    }

    /// A tensor with the values of `data`, on `device`.
    pub fn from_slice(shape: Shape, data: &[f32], device: Device) -> Tensor {
        assert!(data.len() == shape.numel(), "the data doesn't match the shape");
        match device {
            Device::Cpu => Tensor { shape, storage: Storage::Cpu(data.to_vec()) },
            Device::Cuda => {
                let buf = cuda::DevBuf::alloc(data.len() * 4);
                cuda::upload(buf.ptr, data);
                Tensor { shape, storage: Storage::Cuda(buf) }
            }
        }
    }

    /// A tensor of standard normal values scaled by `std`, drawn on the CPU and moved to `device`.
    pub fn randn(shape: Shape, std: f32, rng: &mut Rng, device: Device) -> Tensor {
        let mut data = vec![0.0f32; shape.numel()];
        rng.fill_normal(&mut data, 0.0, std);
        Tensor::from_slice(shape, &data, device)
    }

    /// A tensor of uniform values in [low, high), drawn on the CPU and moved to `device`.
    pub fn rand_uniform(shape: Shape, low: f32, high: f32, rng: &mut Rng, device: Device) -> Tensor {
        let mut data = vec![0.0f32; shape.numel()];
        rng.fill_uniform(&mut data, low, high);
        Tensor::from_slice(shape, &data, device)
    }

    pub fn device(&self) -> Device {
        match &self.storage {
            Storage::Cpu(_) => Device::Cpu,
            Storage::Cuda(_) => Device::Cuda,
        }
    }

    pub fn numel(&self) -> usize {
        self.shape.numel()
    }

    /// The values, copied to the CPU.
    pub fn to_vec(&self) -> Vec<f32> {
        match &self.storage {
            Storage::Cpu(data) => data.clone(),
            Storage::Cuda(buf) => {
                let mut out = vec![0.0f32; self.numel()];
                cuda::download(&mut out, buf.ptr);
                out
            }
        }
    }

    /// The values of a CPU tensor.
    pub fn cpu_data(&self) -> &[f32] {
        match &self.storage {
            Storage::Cpu(data) => data.as_slice(),
            Storage::Cuda(_) => panic!("the tensor is on the GPU"),
        }
    }

    /// The values of a CPU tensor, mutably.
    pub fn cpu_data_mut(&mut self) -> &mut [f32] {
        match &mut self.storage {
            Storage::Cpu(data) => data.as_mut_slice(),
            Storage::Cuda(_) => panic!("the tensor is on the GPU"),
        }
    }

    /// The device address of a CUDA tensor.
    pub fn dev_ptr(&self) -> u64 {
        match &self.storage {
            Storage::Cpu(_) => panic!("the tensor is on the CPU"),
            Storage::Cuda(buf) => buf.ptr,
        }
    }

    /// A copy on `device`.
    pub fn to_device(&self, device: Device) -> Tensor {
        match (&self.storage, device) {
            (Storage::Cpu(data), Device::Cpu) => Tensor { shape: self.shape, storage: Storage::Cpu(data.clone()) },
            (Storage::Cpu(data), Device::Cuda) => Tensor::from_slice(self.shape, data, Device::Cuda),
            (Storage::Cuda(_), Device::Cpu) => Tensor::from_vec(self.shape, self.to_vec()),
            (Storage::Cuda(buf), Device::Cuda) => {
                let copy = cuda::DevBuf::alloc(self.numel() * 4);
                cuda::copy(copy.ptr, buf.ptr, self.numel());
                Tensor { shape: self.shape, storage: Storage::Cuda(copy) }
            }
        }
    }

    /// A copy with another shape of the same size.
    pub fn reshape(&self, shape: Shape) -> Tensor {
        assert!(shape.numel() == self.numel(), "a reshape has to keep the number of elements");
        let mut copy = self.to_device(self.device());
        copy.shape = shape;
        copy
    }

    /// The same values under another shape. On the GPU this is a second handle to the same memory,
    /// not a copy, so the original must outlive it (the autograd graph guarantees that for its
    /// reshapes); on the CPU it is a copy. Use `reshape` unless the copy matters.
    pub fn alias(&self, shape: Shape) -> Tensor {
        assert!(shape.numel() == self.numel(), "an alias has to keep the number of elements");
        match &self.storage {
            Storage::Cpu(data) => Tensor { shape, storage: Storage::Cpu(data.clone()) },
            Storage::Cuda(buf) => Tensor { shape, storage: Storage::Cuda(cuda::DevBuf::alias(buf)) },
        }
    }

    /// Changes the shape in place, keeping the values.
    pub fn reshape_(&mut self, shape: Shape) {
        assert!(shape.numel() == self.numel(), "a reshape has to keep the number of elements");
        self.shape = shape;
    }

    /// Sets every value.
    pub fn fill_(&mut self, value: f32) {
        match &mut self.storage {
            Storage::Cpu(data) => cpu::fill(data, value),
            Storage::Cuda(buf) => cuda::fill(buf.ptr, self.shape.numel(), value),
        }
    }

    /// Copies the values of `other`, which has the same size and device.
    pub fn copy_from(&mut self, other: &Tensor) {
        assert!(self.numel() == other.numel(), "copy_from needs equal sizes");
        match (&mut self.storage, &other.storage) {
            (Storage::Cpu(to), Storage::Cpu(from)) => to.copy_from_slice(from),
            (Storage::Cuda(to), Storage::Cuda(from)) => cuda::copy(to.ptr, from.ptr, other.shape.numel()),
            _ => panic!("copy_from needs tensors on the same device"),
        }
    }

    /// The sum of all values, on the host.
    pub fn sum(&self) -> f32 {
        ops::sum_all(self)
    }

    /// The mean of all values, on the host.
    pub fn mean(&self) -> f32 {
        ops::sum_all(self) / self.numel() as f32
    }
}

impl Clone for Tensor {
    fn clone(&self) -> Tensor {
        self.to_device(self.device())
    }
}

/// A list of row indices, for gathers and scatters. It keeps a host copy and, on the GPU, a device copy.
pub struct Indices {
    values: Vec<i32>,
    gpu: Option<cuda::DevBuf>,
}

impl Indices {
    pub fn new(values: Vec<i32>, device: Device) -> Indices {
        let gpu = match device {
            Device::Cpu => None,
            Device::Cuda => {
                let buf = cuda::DevBuf::alloc(values.len().max(1) * 4);
                cuda::upload_i32(buf.ptr, &values);
                Some(buf)
            }
        };
        Indices { values, gpu }
    }

    pub fn len(&self) -> usize {
        self.values.len()
    }

    pub fn values(&self) -> &[i32] {
        &self.values
    }

    pub fn device(&self) -> Device {
        if self.gpu.is_some() { Device::Cuda } else { Device::Cpu }
    }

    pub fn dev_ptr(&self) -> u64 {
        match &self.gpu {
            Some(buf) => buf.ptr,
            None => panic!("the indices are on the CPU"),
        }
    }
}

/// The CPU threads that kernels may use.
pub fn cpu_threads() -> usize {
    cpu::threads()
}
