//! rt_data: the RTD tensor file format, bundles of named tensors, MNIST import from IDX files, and
//! batching.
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
//!
//! An RTD bundle holds several named tensors in one file, the way `torch.save(model.state_dict())`
//! does (`rt_nn::checkpoint` writes one per model, `scripts/torch/rtd.py` reads and writes both
//! formats from Python):
//!
//! ```text
//! offset 0   magic  "RTDB"
//! offset 4   count  u32  (records)
//! then, per record:
//!            name_len  u32
//!            name      name_len bytes of UTF-8
//!            size      u64  (bytes of the record)
//!            record    one RTD tensor, exactly as `Rtd::encode` writes it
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
        if bytes.len() >= 4 && bytes[0..4] == BUNDLE_MAGIC {
            return Err(String::from("this is an RTD bundle of several tensors, not one tensor: use Bundle::load"));
        }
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
            numel = match numel.checked_mul(d) {
                Some(n) => n,
                None => return Err(String::from("RTD dimensions overflow")),
            };
        }
        let expected = match numel.checked_mul(dtype.size()) {
            Some(n) => n,
            None => return Err(String::from("RTD dimensions overflow")),
        };
        if bytes.len() - header != expected {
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

const BUNDLE_MAGIC: [u8; 4] = [b'R', b'T', b'D', b'B'];

/// Several named tensors in one file, in order: what a PyTorch state_dict is to a model. `rt_nn::checkpoint`
/// stores a model as one, `Tensor::to_rtd` makes the records, and `scripts/torch/rtd.py` reads and
/// writes the same bytes from Python. The layout is in the crate documentation.
pub struct Bundle {
    pub entries: Vec<(String, Rtd)>,
}

impl Bundle {
    pub fn new() -> Bundle {
        Bundle { entries: Vec::new() }
    }

    /// Whether `bytes` start like a bundle (rather than a single RTD tensor, or something else).
    pub fn has_magic(bytes: &[u8]) -> bool {
        bytes.len() >= 4 && bytes[0..4] == BUNDLE_MAGIC
    }

    /// Appends a record. Names should be unique; `get` finds the first.
    pub fn push(&mut self, name: &str, rtd: Rtd) {
        self.entries.push((String::from(name), rtd));
    }

    /// The number of records.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// The record called `name`, if there is one.
    pub fn get(&self, name: &str) -> Option<&Rtd> {
        for (n, rtd) in self.entries.iter() {
            if n.as_str() == name {
                return Some(rtd);
            }
        }
        None
    }

    /// The names, in order.
    pub fn names(&self) -> Vec<String> {
        let mut out = Vec::with_capacity(self.entries.len());
        for (n, _) in self.entries.iter() {
            out.push(n.clone());
        }
        out
    }

    /// The file's bytes.
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&BUNDLE_MAGIC);
        out.extend_from_slice(&(self.entries.len() as u32).to_le_bytes());
        for (name, rtd) in self.entries.iter() {
            let name_bytes = name.as_bytes();
            out.extend_from_slice(&(name_bytes.len() as u32).to_le_bytes());
            out.extend_from_bytes(name_bytes);
            let record = rtd.encode();
            out.extend_from_slice(&(record.len() as u64).to_le_bytes());
            out.extend_from_bytes(&record);
        }
        out
    }

    /// Parses a file's bytes.
    pub fn decode(bytes: &[u8]) -> Result<Bundle, String> {
        if bytes.len() >= 4 && bytes[0..4] == MAGIC {
            return Err(String::from("this is one RTD tensor, not a bundle: use Rtd::load"));
        }
        if bytes.len() < 8 || bytes[0..4] != BUNDLE_MAGIC {
            return Err(String::from("not an RTD bundle: bad magic"));
        }
        let count = le_u32(bytes, 4)? as usize;
        let mut at = 8usize;
        let mut entries: Vec<(String, Rtd)> = Vec::new();
        for _ in 0..count {
            let name_len = le_u32(bytes, at)? as usize;
            at += 4;
            if bytes.len() - at < name_len {
                return Err(String::from("RTD bundle is cut short in a name"));
            }
            let mut name_bytes = Vec::with_capacity(name_len);
            name_bytes.extend_from_bytes(&bytes[at..at + name_len]);
            let name = match String::from_utf8(name_bytes) {
                Ok(n) => n,
                Err(_) => return Err(String::from("an RTD bundle record has a name that is not UTF-8")),
            };
            at += name_len;
            let size = le_u64(bytes, at)? as usize;
            at += 8;
            if bytes.len() - at < size {
                return Err(format!("RTD bundle is cut short in record {}", name));
            }
            let rtd = match Rtd::decode(&bytes[at..at + size]) {
                Ok(r) => r,
                Err(message) => return Err(format!("record {} of the RTD bundle: {}", name, message)),
            };
            at += size;
            entries.push((name, rtd));
        }
        if at != bytes.len() {
            return Err(format!("RTD bundle has {} bytes after its last record", bytes.len() - at));
        }
        Ok(Bundle { entries })
    }

    pub fn save(&self, path: &str) -> std::io::Result<()> {
        std::fs::write(path, self.encode())
    }

    pub fn load(path: &str) -> Result<Bundle, String> {
        match std::fs::read(path) {
            Ok(bytes) => Bundle::decode(&bytes),
            Err(_) => Err(format!("can't read {path}")),
        }
    }
}

/// The little-endian u32 at `at`, or an error if the bytes end first.
fn le_u32(bytes: &[u8], at: usize) -> Result<u32, String> {
    if bytes.len() < at + 4 {
        return Err(String::from("RTD bundle is cut short"));
    }
    Ok(u32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]]))
}

/// The little-endian u64 at `at`, or an error if the bytes end first.
fn le_u64(bytes: &[u8], at: usize) -> Result<u64, String> {
    if bytes.len() < at + 8 {
        return Err(String::from("RTD bundle is cut short"));
    }
    let mut raw = [0u8; 8];
    raw.copy_from_slice(&bytes[at..at + 8]);
    Ok(u64::from_le_bytes(raw))
}
