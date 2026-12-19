//! Tensor shapes of up to four dimensions.

/// A row-major shape with one to four dimensions.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Shape {
    dims: [usize; 4],
    ndim: usize,
}

impl Shape {
    pub fn new(dims: &[usize]) -> Shape {
        assert!(dims.len() >= 1 && dims.len() <= 4, "a shape has one to four dimensions");
        let mut all = [1usize; 4];
        for i in 0..dims.len() {
            all[i] = dims[i];
        }
        Shape { dims: all, ndim: dims.len() }
    }

    pub fn d1(a: usize) -> Shape {
        Shape::new(&[a])
    }

    pub fn d2(a: usize, b: usize) -> Shape {
        Shape::new(&[a, b])
    }

    pub fn d3(a: usize, b: usize, c: usize) -> Shape {
        Shape::new(&[a, b, c])
    }

    pub fn d4(a: usize, b: usize, c: usize, d: usize) -> Shape {
        Shape::new(&[a, b, c, d])
    }

    pub fn ndim(&self) -> usize {
        self.ndim
    }

    /// The size of dimension `i`.
    pub fn dim(&self, i: usize) -> usize {
        assert!(i < self.ndim, "no such dimension");
        self.dims[i]
    }

    /// The dimensions.
    pub fn dims(&self) -> &[usize] {
        let n = self.ndim;
        &self.dims[..n]
    }

    pub fn to_vec(&self) -> Vec<usize> {
        self.dims().to_vec()
    }

    /// The number of elements.
    pub fn numel(&self) -> usize {
        let mut n = 1;
        for i in 0..self.ndim {
            n *= self.dims[i];
        }
        n
    }

    /// The last dimension.
    pub fn cols(&self) -> usize {
        self.dims[self.ndim - 1]
    }

    /// The product of all but the last dimension.
    pub fn rows(&self) -> usize {
        let mut n = 1;
        for i in 0..self.ndim - 1 {
            n *= self.dims[i];
        }
        n
    }

    /// Whether two shapes have the same dimensions.
    pub fn same(&self, other: &Shape) -> bool {
        if self.ndim != other.ndim {
            return false;
        }
        for i in 0..self.ndim {
            if self.dims[i] != other.dims[i] {
                return false;
            }
        }
        true
    }

    /// A text like `[2, 3]`.
    pub fn text(&self) -> String {
        let mut out = String::from("[");
        for i in 0..self.ndim {
            if i > 0 {
                out.push_str(", ");
            }
            out.push_str(&format!("{}", self.dims[i]));
        }
        out.push(']');
        out
    }
}
