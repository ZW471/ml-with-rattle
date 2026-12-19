//! MNIST from RTD files, and shuffled batches of it.

use crate::{DType, Rtd};

/// The MNIST digits: images as bytes, labels as digits 0..=9.
pub struct Mnist {
    /// `count` images of `rows` x `cols` bytes each.
    pub images: Vec<u8>,
    pub labels: Vec<u8>,
    pub count: usize,
    pub rows: usize,
    pub cols: usize,
}

/// One batch, as f32 images scaled to [-1, 1] and i32 labels.
pub struct Batch {
    pub images: Vec<f32>,
    pub labels: Vec<i32>,
    pub size: usize,
}

impl Mnist {
    /// Loads `{dir}/{prefix}_images.rtd` and `{dir}/{prefix}_labels.rtd`, where `prefix` is `train` or `test`.
    pub fn load(dir: &str, prefix: &str) -> Result<Mnist, String> {
        let images = Rtd::load(&format!("{dir}/{prefix}_images.rtd"))?;
        let labels = Rtd::load(&format!("{dir}/{prefix}_labels.rtd"))?;
        if images.dtype != DType::U8 || images.dims.len() != 3 {
            return Err(String::from("the images should be a [count, rows, cols] byte tensor"));
        }
        if labels.dtype != DType::U8 || labels.dims.len() != 1 || labels.dims[0] != images.dims[0] {
            return Err(String::from("the labels should be a [count] byte tensor matching the images"));
        }
        for &label in labels.bytes.iter() {
            if label > 9 {
                return Err(format!("label {} is out of range 0..=9", label));
            }
        }
        Ok(Mnist { count: images.dims[0], rows: images.dims[1], cols: images.dims[2], images: images.bytes, labels: labels.bytes })
    }

    /// Pixels per image.
    pub fn pixels(&self) -> usize {
        self.rows * self.cols
    }

    /// Image `index` as f32 values in [-1, 1], written into `out`.
    pub fn image_into(&self, index: usize, out: &mut [f32]) {
        let n = self.pixels();
        let bytes = &self.images[index * n..(index + 1) * n];
        for i in 0..n {
            out[i] = bytes[i] as f32 / 127.5 - 1.0;
        }
    }

    /// The images at `indices` as one batch.
    pub fn batch(&self, indices: &[usize]) -> Batch {
        let n = self.pixels();
        let mut images = vec![0.0f32; indices.len() * n];
        let mut labels = Vec::with_capacity(indices.len());
        for (b, &index) in indices.iter().enumerate() {
            self.image_into(index, &mut images[b * n..(b + 1) * n]);
            labels.push(self.labels[index] as i32);
        }
        Batch { images, labels, size: indices.len() }
    }
}

/// Deals out the indices 0..count in a shuffled order, `batch_size` at a time, reshuffling each epoch.
pub struct Shuffler {
    order: Vec<usize>,
    next: usize,
    batch_size: usize,
    state: u64,
}

impl Shuffler {
    pub fn new(count: usize, batch_size: usize, seed: u64) -> Shuffler {
        assert!(batch_size >= 1 && batch_size <= count, "the batch size must be between 1 and the number of items");
        let mut shuffler = Shuffler { order: (0..count).collect(), next: 0, batch_size, state: seed | 1 };
        shuffler.shuffle();
        shuffler
    }

    fn random(&mut self) -> u64 {
        // xorshift64*
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn shuffle(&mut self) {
        let n = self.order.len();
        for i in (1..n).rev() {
            let j = (self.random() % (i as u64 + 1)) as usize;
            self.order.swap(i, j);
        }
        self.next = 0;
    }

    /// Batches per epoch (the last partial batch is dropped).
    pub fn batches_per_epoch(&self) -> usize {
        self.order.len() / self.batch_size
    }

    /// The next batch of indices, reshuffling when an epoch ends.
    pub fn next_batch(&mut self) -> &[usize] {
        if self.next + self.batch_size > self.order.len() {
            self.shuffle();
        }
        let start = self.next;
        self.next += self.batch_size;
        &self.order[start..start + self.batch_size]
    }
}
