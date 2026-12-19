//! The IDX format that the original MNIST files use: a big-endian header of a zero word, a type code,
//! a dimension count, then one u32 per dimension, then the elements.

use crate::{DType, Rtd};

/// Parses an IDX file into an RTD tensor. Supports unsigned bytes (0x08), i32 (0x0C) and f32 (0x0D).
pub fn parse_idx(bytes: &[u8]) -> Result<Rtd, String> {
    if bytes.len() < 4 || bytes[0] != 0 || bytes[1] != 0 {
        return Err(String::from("not an IDX file"));
    }
    let code = bytes[2];
    let ndim = bytes[3] as usize;
    let header = 4 + 4 * ndim;
    if bytes.len() < header {
        return Err(String::from("IDX header is cut short"));
    }
    let mut dims = Vec::with_capacity(ndim);
    let mut numel: usize = 1;
    for i in 0..ndim {
        let at = 4 + 4 * i;
        let d = u32::from_be_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]]) as usize;
        dims.push(d);
        numel *= d;
    }
    let data = &bytes[header..];
    match code {
        0x08 => {
            if data.len() != numel {
                return Err(format!("IDX has {} bytes for {} elements", data.len(), numel));
            }
            let mut copy = Vec::with_capacity(data.len());
            copy.extend_from_bytes(data);
            Ok(Rtd::from_u8(&dims, copy))
        }
        0x0C => {
            if data.len() != 4 * numel {
                return Err(String::from("IDX i32 data doesn't match its shape"));
            }
            let mut values = Vec::with_capacity(numel);
            for i in 0..numel {
                values.push(i32::from_be_bytes([data[4 * i], data[4 * i + 1], data[4 * i + 2], data[4 * i + 3]]));
            }
            Ok(Rtd::from_i32(&dims, &values))
        }
        0x0D => {
            if data.len() != 4 * numel {
                return Err(String::from("IDX f32 data doesn't match its shape"));
            }
            let mut values = Vec::with_capacity(numel);
            for i in 0..numel {
                values.push(f32::from_be_bytes([data[4 * i], data[4 * i + 1], data[4 * i + 2], data[4 * i + 3]]));
            }
            Ok(Rtd::from_f32(&dims, &values))
        }
        other => Err(format!("unsupported IDX type code {other:#x}")),
    }
}

/// Reads an IDX file from disk.
pub fn load_idx(path: &str) -> Result<Rtd, String> {
    match std::fs::read(path) {
        Ok(bytes) => parse_idx(&bytes),
        Err(_) => Err(format!("can't read {path}")),
    }
}

/// Converts the four MNIST IDX files in `idx_dir` to RTD files in `out_dir`, and returns their shapes.
pub fn convert_mnist(idx_dir: &str, out_dir: &str) -> Result<Vec<String>, String> {
    let pairs = [
        ("train-images-idx3-ubyte", "train_images.rtd"),
        ("train-labels-idx1-ubyte", "train_labels.rtd"),
        ("t10k-images-idx3-ubyte", "test_images.rtd"),
        ("t10k-labels-idx1-ubyte", "test_labels.rtd"),
    ];
    let mut report = Vec::new();
    for &(from, to) in pairs.iter() {
        let rtd = load_idx(&format!("{}/{}", idx_dir, from))?;
        if rtd.dtype != DType::U8 {
            return Err(format!("{} isn't a byte tensor", from));
        }
        let path = format!("{}/{}", out_dir, to);
        if rtd.save(&path).is_err() {
            return Err(format!("can't write {}", path));
        }
        report.push(format!("{}: {:?} u8, {} bytes", to, rtd.dims, rtd.bytes.len()));
    }
    Ok(report)
}
