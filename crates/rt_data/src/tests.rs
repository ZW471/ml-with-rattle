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

#[test]
fn bundles_keep_names_order_and_dtypes() {
    let mut bundle = Bundle::new();
    bundle.push("w", Rtd::from_f32(&[2, 2], &[1.0, 2.0, 3.0, 4.0]));
    bundle.push("labels", Rtd::from_u8(&[3], vec![7, 8, 9]));
    bundle.push("ids", Rtd::from_i32(&[1], &[-5]));
    let bytes = bundle.encode();
    // The layout as documented: the magic, the record count, then each record's name, size and bytes.
    assert!(eq_bytes(&bytes[0..4], b"RTDB"));
    assert!(eq_bytes(&bytes[4..8], &[3, 0, 0, 0]));
    assert!(eq_bytes(&bytes[8..12], &[1, 0, 0, 0]));
    assert_eq!(bytes[12], b'w');
    assert!(eq_bytes(&bytes[13..21], &[40, 0, 0, 0, 0, 0, 0, 0])); // a 24-byte header and 16 data bytes
    assert!(eq_bytes(&bytes[21..25], b"RTD1"));
    assert!(Bundle::has_magic(&bytes));
    assert!(!Bundle::has_magic(b"RTD1"));

    let back = Bundle::decode(&bytes).unwrap();
    assert_eq!(back.len(), 3);
    assert!(back.names()[1].as_str() == "labels");
    assert_eq!(back.get("w").unwrap().dims, vec![2usize, 2]);
    assert_eq!(back.get("w").unwrap().to_f32(), vec![1.0f32, 2.0, 3.0, 4.0]);
    assert!(eq_bytes(back.get("labels").unwrap().as_u8(), &[7, 8, 9]));
    assert_eq!(back.get("ids").unwrap().to_i32(), vec![-5i32]);
    assert!(back.get("missing").is_none());
    assert_eq!(Bundle::decode(&Bundle::new().encode()).unwrap().len(), 0);

    // A bundle is not a tensor and a tensor is not a bundle; cut or padded files are refused.
    assert!(Rtd::decode(&bytes).is_err());
    assert!(Bundle::decode(&Rtd::from_u8(&[1], vec![1]).encode()).is_err());
    assert!(Bundle::decode(&bytes[..bytes.len() - 1]).is_err());
    assert!(Bundle::decode(&bytes[..20]).is_err());
    let mut padded = bytes.clone();
    padded.push(0);
    assert!(Bundle::decode(&padded).is_err());

    let path = "/tmp/rt_data_bundle_test.rtdb";
    bundle.save(path).unwrap();
    let loaded = Bundle::load(path).unwrap();
    assert_eq!(loaded.len(), 3);
    assert_eq!(loaded.get("ids").unwrap().to_i32(), vec![-5i32]);
    assert!(Bundle::load("/nonexistent/bundle.rtdb").is_err());
}

#[test]
fn corrupt_dimensions_are_an_error_not_a_panic() {
    // One dimension that claims usize::MAX elements; then two dimensions of 2^33, whose product overflows.
    let mut huge = Rtd::from_f32(&[1], &[1.0]).encode();
    for b in huge[8..16].iter_mut() {
        *b = 0xFF;
    }
    assert!(Rtd::decode(&huge).is_err());
    let mut two = Rtd::from_f32(&[1, 1], &[1.0]).encode();
    two[8] = 0;
    two[12] = 2;
    two[16] = 0;
    two[20] = 2;
    assert!(Rtd::decode(&two).is_err());
    // The same record inside a bundle: its dimension is the 8 bytes before its 4 data bytes.
    let mut bundle = Bundle::new();
    bundle.push("x", Rtd::from_f32(&[1], &[1.0]));
    let mut bytes = bundle.encode();
    let n = bytes.len();
    for b in bytes[n - 12..n - 4].iter_mut() {
        *b = 0xFF;
    }
    assert!(Bundle::decode(&bytes).is_err());
}
