//! Tiny command-line parsing shared by the examples: `--name value` pairs.

pub struct Args {
    words: Vec<String>,
}

impl Args {
    pub fn from_env() -> Args {
        Args { words: std::env::args().collect() }
    }

    /// The value after `--name`, or `default`.
    pub fn text(&self, name: &str, default: &str) -> String {
        let flag = format!("--{}", name);
        let mut i = 1;
        while i + 1 < self.words.len() {
            if self.words[i] == flag {
                return self.words[i + 1].clone();
            }
            i += 1;
        }
        String::from(default)
    }

    pub fn usize(&self, name: &str, default: usize) -> usize {
        let text = self.text(name, "");
        if text.is_empty() {
            return default;
        }
        match text.parse::<usize>() {
            Ok(v) => v,
            Err(_) => {
                eprintln!("--{} needs a whole number, not {}", name, text);
                std::process::exit(2);
            }
        }
    }

    pub fn f32(&self, name: &str, default: f32) -> f32 {
        let text = self.text(name, "");
        if text.is_empty() {
            return default;
        }
        match text.parse::<f32>() {
            Ok(v) => v,
            Err(_) => {
                eprintln!("--{} needs a number, not {}", name, text);
                std::process::exit(2);
            }
        }
    }

    /// Whether `--name` is present at all.
    pub fn flag(&self, name: &str) -> bool {
        let flag = format!("--{}", name);
        self.words.iter().any(|w| *w == flag)
    }
}
