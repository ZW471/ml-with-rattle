//! Encodes a text file as character tokens in the RTD format, for the language-model example.
//!
//!     text_to_rtd INPUT.txt OUT_DIR
//!
//! Writes OUT_DIR/tokens.rtd ([n] i32: the index of each byte in the vocabulary) and
//! OUT_DIR/vocab.rtd ([v] i32: the byte value of each vocabulary entry, in increasing order).

use rt_data::Rtd;

fn main() -> u8 {
    let args: Vec<String> = std::env::args().collect();
    if args.len() != 3 {
        eprintln!("usage: text_to_rtd INPUT.txt OUT_DIR");
        return 2;
    }
    let text = match std::fs::read(&args[1]) {
        Ok(bytes) => bytes,
        Err(_) => {
            eprintln!("can't read {}", args[1]);
            return 1;
        }
    };
    let out_dir = &args[2];
    if std::fs::create_dir_all(out_dir).is_err() {
        eprintln!("can't create {}", out_dir);
        return 1;
    }
    let mut present = [false; 256];
    for &byte in text.iter() {
        present[byte as usize] = true;
    }
    let mut index_of = [-1i32; 256];
    let mut vocab: Vec<i32> = Vec::new();
    for byte in 0..256usize {
        if present[byte] {
            index_of[byte] = vocab.len() as i32;
            vocab.push(byte as i32);
        }
    }
    let mut tokens: Vec<i32> = Vec::with_capacity(text.len());
    for &byte in text.iter() {
        tokens.push(index_of[byte as usize]);
    }
    let tokens_path = format!("{}/tokens.rtd", out_dir);
    let vocab_path = format!("{}/vocab.rtd", out_dir);
    if Rtd::from_i32(&[tokens.len()], &tokens).save(&tokens_path).is_err() || Rtd::from_i32(&[vocab.len()], &vocab).save(&vocab_path).is_err() {
        eprintln!("can't write to {}", out_dir);
        return 1;
    }
    println!("{} characters, vocabulary of {} -> {} and {}", tokens.len(), vocab.len(), tokens_path, vocab_path);
    0
}
