//! A PNG encoder for 8-bit RGB images. The image data goes into one IDAT chunk as a zlib stream of
//! stored (uncompressed) deflate blocks, so no compressor is needed; files are about three bytes per
//! pixel, which is fine for plots.

/// CRC-32 (IEEE, reflected) of `bytes`, as PNG chunks need.
pub fn crc32(bytes: &[u8]) -> u32 {
    let mut crc: u32 = 0xFFFF_FFFF;
    for &byte in bytes {
        crc ^= byte as u32;
        for _ in 0..8 {
            let mask = 0u32.wrapping_sub(crc & 1);
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

/// Adler-32 of `bytes`, as a zlib stream needs.
pub fn adler32(bytes: &[u8]) -> u32 {
    let mut a: u32 = 1;
    let mut b: u32 = 0;
    // 5552 is the most bytes before the sums can overflow a u32.
    for chunk in bytes.chunks(5552) {
        for &byte in chunk {
            a += byte as u32;
            b += a;
        }
        a %= 65521;
        b %= 65521;
    }
    (b << 16) | a
}

fn push_u32_be(out: &mut Vec<u8>, value: u32) {
    out.extend_from_slice(&value.to_be_bytes());
}

/// Appends one chunk: length, type, data, CRC of type and data.
fn chunk(out: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
    push_u32_be(out, data.len() as u32);
    let start = out.len();
    out.extend_from_slice(kind);
    out.extend_from_slice(data);
    let crc = crc32(&out[start..]);
    push_u32_be(out, crc);
}

/// A zlib stream holding `raw` in stored blocks of at most 65535 bytes.
pub fn zlib_stored(raw: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(raw.len() + raw.len() / 65535 * 5 + 16);
    out.push(0x78); // deflate, 32 KiB window
    out.push(0x01); // no preset dictionary, fastest compression level, header check passes
    let mut offset = 0;
    if raw.is_empty() {
        out.extend_from_slice(&[1, 0, 0, 0xFF, 0xFF]);
    }
    while offset < raw.len() {
        let len = (raw.len() - offset).min(65535);
        let last = offset + len == raw.len();
        out.push(if last { 1 } else { 0 });
        out.extend_from_slice(&(len as u16).to_le_bytes());
        out.extend_from_slice(&(!(len as u16)).to_le_bytes());
        out.extend_from_copies(&raw[offset..offset + len]);
        offset += len;
    }
    push_u32_be(&mut out, adler32(raw));
    out
}

/// Encodes a `width` x `height` image of RGB bytes (three per pixel, row-major) as a PNG file.
pub fn encode_png(width: usize, height: usize, rgb: &[u8]) -> Vec<u8> {
    assert!(rgb.len() == width * height * 3, "the pixel buffer doesn't match the size");
    let mut raw = Vec::with_capacity((width * 3 + 1) * height);
    for row in 0..height {
        raw.push(0); // filter type: none
        raw.extend_from_copies(&rgb[row * width * 3..(row + 1) * width * 3]);
    }
    let idat = zlib_stored(&raw);

    let mut out = Vec::with_capacity(idat.len() + 64);
    out.extend_from_slice(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]);
    let mut ihdr = Vec::with_capacity(13);
    push_u32_be(&mut ihdr, width as u32);
    push_u32_be(&mut ihdr, height as u32);
    ihdr.push(8); // bit depth
    ihdr.push(2); // color type: truecolor
    ihdr.push(0); // compression
    ihdr.push(0); // filter
    ihdr.push(0); // no interlace
    chunk(&mut out, b"IHDR", &ihdr);
    chunk(&mut out, b"IDAT", &idat);
    chunk(&mut out, b"IEND", &[]);
    out
}
