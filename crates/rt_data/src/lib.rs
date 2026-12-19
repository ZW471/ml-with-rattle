//! rt_data: the RTD tensor file format, MNIST import from IDX files, and batching.
//!
//! An RTD file is a row-major tensor with a 8 + 8 * ndim byte header, little-endian throughout:
//!
//! ```text
//! offset 0   magic  "RTD1"
//! offset 4   dtype  u8   (0 = u8, 1 = f32, 2 = i32)
//! offset 5   ndim   u8
//! offset 6   pad    u16  (zero)
//! offset 8   dims   ndim x u64
//! then       data   numel x size_of(dtype) bytes
//! ```

pub mod cli;
pub mod idx;
pub mod mnist;

pub use cli::Args;
pub use mnist::{Batch, Mnist, Shuffler};

#[cfg(test)]
mod tests;

/// The element type of an RTD tensor.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum DType {
    U8,
    F32,
    I32,
}

impl DType {
    pub fn code(self) -> u8 {
        match self {
            DType::U8 => 0,
            DType::F32 => 1,
            DType::I32 => 2,
        }
    }

    pub fn from_code(code: u8) -> Result<DType, String> {
        match code {
            0 => Ok(DType::U8),
            1 => Ok(DType::F32),
            2 => Ok(DType::I32),
            other => Err(format!("unknown RTD dtype code {other}")),
        }
    }

    pub fn size(self) -> usize {
        match self {
            DType::U8 => 1,
            DType::F32 => 4,
            DType::I32 => 4,
        }
    }
}

/// A tensor as stored in an RTD file: a dtype, a shape and the raw little-endian bytes.
pub struct Rtd {
    pub dtype: DType,
    pub dims: Vec<usize>,
    pub bytes: Vec<u8>,
}

const MAGIC: [u8; 4] = [b'R', b'T', b'D', b'1'];

impl Rtd {
    pub fn from_u8(dims: &[usize], data: Vec<u8>) -> Rtd {
        let rtd = Rtd { dtype: DType::U8, dims: dims.to_vec(), bytes: data };
        rtd.check();
        rtd
    }

    pub fn from_f32(dims: &[usize], data: &[f32]) -> Rtd {
        let mut bytes = Vec::with_capacity(data.len() * 4);
        for &v in data {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        let rtd = Rtd { dtype: DType::F32, dims: dims.to_vec(), bytes };
        rtd.check();
        rtd
    }

    pub fn from_i32(dims: &[usize], data: &[i32]) -> Rtd {
        let mut bytes = Vec::with_capacity(data.len() * 4);
        for &v in data {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        let rtd = Rtd { dtype: DType::I32, dims: dims.to_vec(), bytes };
        rtd.check();
        rtd
    }

    fn check(&self) {
        assert!(self.bytes.len() == self.numel() * self.dtype.size(), "the RTD data doesn't match its shape");
    }

    /// The number of elements.
    pub fn numel(&self) -> usize {
        let mut n = 1;
        for &d in &self.dims {
            n *= d;
        }
        n
    }

    /// The elements as u8; panics for another dtype.
    pub fn as_u8(&self) -> &[u8] {
        assert!(self.dtype == DType::U8, "the tensor isn't u8");
        &self.bytes
    }

    /// The elements converted to f32, whatever the dtype.
    pub fn to_f32(&self) -> Vec<f32> {
        let n = self.numel();
        let mut out = Vec::with_capacity(n);
        match self.dtype {
            DType::U8 => {
                for &b in &self.bytes {
                    out.push(b as f32);
                }
            }
            DType::F32 => {
                for i in 0..n {
                    out.push(f32::from_le_bytes([self.bytes[4 * i], self.bytes[4 * i + 1], self.bytes[4 * i + 2], self.bytes[4 * i + 3]]));
                }
            }
            DType::I32 => {
                for i in 0..n {
                    out.push(i32::from_le_bytes([self.bytes[4 * i], self.bytes[4 * i + 1], self.bytes[4 * i + 2], self.bytes[4 * i + 3]]) as f32);
                }
            }
        }
        out
    }

    /// The elements converted to i32, whatever the dtype (floats are truncated).
    pub fn to_i32(&self) -> Vec<i32> {
        let n = self.numel();
        let mut out = Vec::with_capacity(n);
        match self.dtype {
            DType::U8 => {
                for &b in &self.bytes {
                    out.push(b as i32);
                }
            }
            DType::F32 => {
                for v in self.to_f32() {
                    out.push(v as i32);
                }
            }
            DType::I32 => {
                for i in 0..n {
                    out.push(i32::from_le_bytes([self.bytes[4 * i], self.bytes[4 * i + 1], self.bytes[4 * i + 2], self.bytes[4 * i + 3]]));
                }
            }
        }
        out
    }

    /// The file's bytes.
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(8 + 8 * self.dims.len() + self.bytes.len());
        out.extend_from_slice(&MAGIC);
        out.push(self.dtype.code());
        out.push(self.dims.len() as u8);
        out.extend_from_slice(&[0, 0]);
        for &d in &self.dims {
            out.extend_from_slice(&(d as u64).to_le_bytes());
        }
        out.extend_from_bytes(&self.bytes);
        out
    }

    /// Parses a file's bytes.
    pub fn decode(bytes: &[u8]) -> Result<Rtd, String> {
        if bytes.len() < 8 || bytes[0..4] != MAGIC {
            return Err(String::from("not an RTD file: bad magic"));
        }
        let dtype = DType::from_code(bytes[4])?;
        let ndim = bytes[5] as usize;
        let header = 8 + 8 * ndim;
        if bytes.len() < header {
            return Err(String::from("RTD header is cut short"));
        }
        let mut dims = Vec::with_capacity(ndim);
        let mut numel: usize = 1;
        for i in 0..ndim {
            let at = 8 + 8 * i;
            let mut raw = [0u8; 8];
            raw.copy_from_slice(&bytes[at..at + 8]);
            let d = u64::from_le_bytes(raw) as usize;
            dims.push(d);
            numel *= d;
        }
        let expected = numel * dtype.size();
        if bytes.len() != header + expected {
            return Err(format!("RTD data has {} bytes but the shape needs {}", bytes.len() - header, expected));
        }
        let mut data = Vec::with_capacity(bytes.len() - header);
        data.extend_from_bytes(&bytes[header..]);
        Ok(Rtd { dtype, dims, bytes: data })
    }

    pub fn save(&self, path: &str) -> std::io::Result<()> {
        std::fs::write(path, self.encode())
    }

    pub fn load(path: &str) -> Result<Rtd, String> {
        match std::fs::read(path) {
            Ok(bytes) => Rtd::decode(&bytes),
            Err(_) => Err(format!("can't read {path}")),
        }
    }
}
