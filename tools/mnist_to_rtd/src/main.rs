//! Converts the four MNIST IDX files to the RTD format.
//!
//!     mnist_to_rtd IDX_DIR OUT_DIR
//!
//! IDX_DIR holds train-images-idx3-ubyte, train-labels-idx1-ubyte, t10k-images-idx3-ubyte and
//! t10k-labels-idx1-ubyte (gunzipped). OUT_DIR receives train_images.rtd, train_labels.rtd,
//! test_images.rtd and test_labels.rtd.

fn main() -> u8 {
    let args: Vec<String> = std::env::args().collect();
    if args.len() != 3 {
        eprintln!("usage: mnist_to_rtd IDX_DIR OUT_DIR");
        return 2;
    }
    let idx_dir = &args[1];
    let out_dir = &args[2];
    if std::fs::create_dir_all(out_dir).is_err() {
        eprintln!("can't create {}", out_dir);
        return 1;
    }
    match rt_data::idx::convert_mnist(idx_dir, out_dir) {
        Ok(report) => {
            for line in report.iter() {
                println!("{}", line);
            }
            // Read one file back as a check.
            match rt_data::Mnist::load(out_dir, "train") {
                Ok(mnist) => {
                    let mut counts = [0usize; 10];
                    for &label in mnist.labels.iter() {
                        if (label as usize) < counts.len() {
                            counts[label as usize] += 1;
                        }
                    }
                    println!("{} training images of {}x{}; label counts {:?}", mnist.count, mnist.rows, mnist.cols, counts);
                    0
                }
                Err(message) => {
                    eprintln!("written files don't read back: {}", message);
                    1
                }
            }
        }
        Err(message) => {
            eprintln!("error: {}", message);
            1
        }
    }
}
