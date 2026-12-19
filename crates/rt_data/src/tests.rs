use super::*;

fn eq_bytes(a: &[u8], b: &[u8]) -> bool {
    a.len() == b.len() && a.iter().zip(b.iter()).all(|(x, y)| x == y)
}

#[test]
fn rtd_round_trips_every_dtype() {
    let bytes = Rtd::from_u8(&[2, 3], vec![1, 2, 3, 4, 5, 6]);
    let back = Rtd::decode(&bytes.encode()).unwrap();
    assert_eq!(back.dtype, DType::U8);
    assert_eq!(back.dims, vec![2usize, 3]);
    assert!(eq_bytes(back.as_u8(), &[1, 2, 3, 4, 5, 6]));

    let floats = Rtd::from_f32(&[4], &[0.5, -1.0, 3.25, 1.0e-7]);
    let back = Rtd::decode(&floats.encode()).unwrap();
    assert_eq!(back.dtype, DType::F32);
    assert_eq!(back.to_f32(), vec![0.5f32, -1.0, 3.25, 1.0e-7]);

    let ints = Rtd::from_i32(&[1, 1, 2], &[-7, 70000]);
    let back = Rtd::decode(&ints.encode()).unwrap();
    assert_eq!(back.to_i32(), vec![-7i32, 70000]);
    assert_eq!(back.to_f32(), vec![-7.0f32, 70000.0]);
}

#[test]
fn rtd_header_is_as_documented() {
    let rtd = Rtd::from_u8(&[300], vec![7; 300]);
    let bytes = rtd.encode();
    assert!(eq_bytes(&bytes[0..4], b"RTD1"));
    assert_eq!(bytes[4], 0);
    assert_eq!(bytes[5], 1);
    assert!(eq_bytes(&bytes[8..16], &[44, 1, 0, 0, 0, 0, 0, 0]));
    assert_eq!(bytes.len(), 16 + 300);
    assert!(Rtd::decode(&bytes[..bytes.len() - 1]).is_err());
    let bad: [u8; 4] = [b'n', b'o', b'p', b'e'];
    assert!(Rtd::decode(&bad).is_err());
}

#[test]
fn idx_parses_mnist_style_headers() {
    // Two 2x2 images.
    let mut file: Vec<u8> = vec![0, 0, 0x08, 3, 0, 0, 0, 2, 0, 0, 0, 2, 0, 0, 0, 2];
    file.extend_from_slice(&[10, 20, 30, 40, 50, 60, 70, 80]);
    let rtd = idx::parse_idx(&file).unwrap();
    assert_eq!(rtd.dims, vec![2usize, 2, 2]);
    assert_eq!(rtd.as_u8()[5], 60);
    // Labels.
    let labels = idx::parse_idx(&[0, 0, 0x08, 1, 0, 0, 0, 3, 5, 0, 9]).unwrap();
    assert_eq!(labels.dims, vec![3usize]);
    assert!(eq_bytes(labels.as_u8(), &[5, 0, 9]));
    assert!(idx::parse_idx(&[1, 2, 3]).is_err());
}

#[test]
fn batches_scale_pixels_and_shuffle_everything() {
    let mnist = Mnist { images: vec![0, 255, 128, 64, 255, 0, 0, 0], labels: vec![3, 8], count: 2, rows: 2, cols: 2 };
    let batch = mnist.batch(&[1, 0]);
    assert_eq!(batch.size, 2);
    assert_eq!(batch.labels, vec![8i32, 3]);
    assert_eq!(batch.images[0], 1.0);
    assert_eq!(batch.images[1], -1.0);
    assert_eq!(batch.images[4], -1.0);
    assert_eq!(batch.images[5], 1.0);

    let mut shuffler = mnist::Shuffler::new(10, 3, 42);
    assert_eq!(shuffler.batches_per_epoch(), 3);
    let mut seen = vec![false; 10];
    for _ in 0..3 {
        for &i in shuffler.next_batch() {
            seen[i] = true;
        }
    }
    assert_eq!(seen.iter().filter(|&&s| s).count(), 9);
    // The next call starts a new epoch without panicking.
    assert_eq!(shuffler.next_batch().len(), 3);
}
