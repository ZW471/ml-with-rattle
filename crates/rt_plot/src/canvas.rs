//! An RGB raster with the few drawing primitives the figures need.

use crate::font;

/// A color, as red, green and blue bytes.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Rgb(pub u8, pub u8, pub u8);

impl Rgb {
    pub const WHITE: Rgb = Rgb(255, 255, 255);
    pub const BLACK: Rgb = Rgb(0, 0, 0);
    pub const GRAY: Rgb = Rgb(128, 128, 128);
    pub const LIGHT_GRAY: Rgb = Rgb(220, 220, 220);

    /// The default cycle of series colors (matplotlib's tab10).
    pub fn cycle(index: usize) -> Rgb {
        static CYCLE: [Rgb; 10] = [
            Rgb(31, 119, 180),
            Rgb(255, 127, 14),
            Rgb(44, 160, 44),
            Rgb(214, 39, 40),
            Rgb(148, 103, 189),
            Rgb(140, 86, 75),
            Rgb(227, 119, 194),
            Rgb(127, 127, 127),
            Rgb(188, 189, 34),
            Rgb(23, 190, 207),
        ];
        CYCLE[index % 10]
    }

    /// A gray level.
    pub fn gray(level: u8) -> Rgb {
        Rgb(level, level, level)
    }
}

/// A `width` x `height` image of RGB bytes, row-major, three bytes per pixel.
pub struct Canvas {
    pub width: usize,
    pub height: usize,
    pub pixels: Vec<u8>,
}

impl Canvas {
    /// A canvas filled with `background`.
    pub fn new(width: usize, height: usize, background: Rgb) -> Canvas {
        let mut pixels = Vec::with_capacity(width * height * 3);
        for _ in 0..width * height {
            pixels.push(background.0);
            pixels.push(background.1);
            pixels.push(background.2);
        }
        Canvas { width, height, pixels }
    }

    /// Sets one pixel; coordinates outside the canvas are ignored.
    #[inline(always)]
    pub fn set(&mut self, x: i64, y: i64, color: Rgb) {
        if x < 0 || y < 0 || x >= self.width as i64 || y >= self.height as i64 {
            return;
        }
        let at = (y as usize * self.width + x as usize) * 3;
        self.pixels[at] = color.0;
        self.pixels[at + 1] = color.1;
        self.pixels[at + 2] = color.2;
    }

    /// The pixel at (x, y), or black outside the canvas.
    pub fn get(&self, x: usize, y: usize) -> Rgb {
        if x >= self.width || y >= self.height {
            return Rgb::BLACK;
        }
        let at = (y * self.width + x) * 3;
        Rgb(self.pixels[at], self.pixels[at + 1], self.pixels[at + 2])
    }

    /// Fills the rectangle with corner (x, y) and the given size, clipped to the canvas.
    pub fn fill_rect(&mut self, x: i64, y: i64, w: i64, h: i64, color: Rgb) {
        let x0 = x.max(0);
        let y0 = y.max(0);
        let x1 = (x + w).min(self.width as i64);
        let y1 = (y + h).min(self.height as i64);
        let mut yy = y0;
        while yy < y1 {
            let mut xx = x0;
            while xx < x1 {
                self.set(xx, yy, color);
                xx += 1;
            }
            yy += 1;
        }
    }

    /// Outlines the rectangle, one pixel wide.
    pub fn rect(&mut self, x: i64, y: i64, w: i64, h: i64, color: Rgb) {
        self.line(x, y, x + w - 1, y, color);
        self.line(x, y + h - 1, x + w - 1, y + h - 1, color);
        self.line(x, y, x, y + h - 1, color);
        self.line(x + w - 1, y, x + w - 1, y + h - 1, color);
    }

    /// Draws a one-pixel line with Bresenham's algorithm.
    pub fn line(&mut self, x0: i64, y0: i64, x1: i64, y1: i64, color: Rgb) {
        let dx = (x1 - x0).abs();
        let dy = -(y1 - y0).abs();
        let sx: i64 = if x0 < x1 { 1 } else { -1 };
        let sy: i64 = if y0 < y1 { 1 } else { -1 };
        let mut err = dx + dy;
        let mut x = x0;
        let mut y = y0;
        loop {
            self.set(x, y, color);
            if x == x1 && y == y1 {
                break;
            }
            let e2 = 2 * err;
            if e2 >= dy {
                err += dy;
                x += sx;
            }
            if e2 <= dx {
                err += dx;
                y += sy;
            }
        }
    }

    /// A line `thickness` pixels wide, drawn as parallel one-pixel lines.
    pub fn thick_line(&mut self, x0: i64, y0: i64, x1: i64, y1: i64, thickness: i64, color: Rgb) {
        let steep = (y1 - y0).abs() > (x1 - x0).abs();
        let half = thickness / 2;
        let mut offset = -half;
        while offset < thickness - half {
            if steep {
                self.line(x0 + offset, y0, x1 + offset, y1, color);
            } else {
                self.line(x0, y0 + offset, x1, y1 + offset, color);
            }
            offset += 1;
        }
    }

    /// A filled disc, for markers.
    pub fn disc(&mut self, cx: i64, cy: i64, radius: i64, color: Rgb) {
        let mut dy = -radius;
        while dy <= radius {
            let mut dx = -radius;
            while dx <= radius {
                if dx * dx + dy * dy <= radius * radius {
                    self.set(cx + dx, cy + dy, color);
                }
                dx += 1;
            }
            dy += 1;
        }
    }

    /// Draws `text` with its top-left corner at (x, y), each font pixel `scale` pixels wide.
    pub fn text(&mut self, x: i64, y: i64, text: &str, color: Rgb, scale: i64) {
        let mut pen = x;
        for byte in text.bytes() {
            let glyph = font::glyph(byte);
            for column in 0..font::WIDTH {
                let bits: u8 = glyph[column];
                for row in 0..font::HEIGHT {
                    if (bits >> row) & 1 == 1 {
                        self.fill_rect(pen + column as i64 * scale, y + row as i64 * scale, scale, scale, color);
                    }
                }
            }
            pen += font::ADVANCE as i64 * scale;
        }
    }

    /// The width in pixels that `text` takes at `scale`.
    pub fn text_width(text: &str, scale: i64) -> i64 {
        text.len() as i64 * font::ADVANCE as i64 * scale
    }

    /// The height in pixels of one line of text at `scale`.
    pub fn text_height(scale: i64) -> i64 {
        font::HEIGHT as i64 * scale
    }

    /// Draws `text` centered on `cx`.
    pub fn text_centered(&mut self, cx: i64, y: i64, text: &str, color: Rgb, scale: i64) {
        self.text(cx - Canvas::text_width(text, scale) / 2, y, text, color, scale);
    }

    /// Draws `text` ending at `right`.
    pub fn text_right(&mut self, right: i64, y: i64, text: &str, color: Rgb, scale: i64) {
        self.text(right - Canvas::text_width(text, scale), y, text, color, scale);
    }

    /// Blits a `w` x `h` grayscale image whose values lie in [lo, hi], each source pixel `scale` pixels wide.
    pub fn blit_gray(&mut self, x: i64, y: i64, w: usize, h: usize, values: &[f32], lo: f32, hi: f32, scale: i64) {
        let span = if hi > lo { hi - lo } else { 1.0 };
        for row in 0..h {
            for col in 0..w {
                let v = values[row * w + col];
                let unit = ((v - lo) / span).max(0.0).min(1.0);
                let level = (unit * 255.0 + 0.5) as u8;
                self.fill_rect(x + col as i64 * scale, y + row as i64 * scale, scale, scale, Rgb::gray(level));
            }
        }
    }

    /// Copies `other` onto this canvas with its top-left corner at (x, y), clipped to the canvas.
    pub fn blit(&mut self, x: i64, y: i64, other: &Canvas) {
        for row in 0..other.height {
            for col in 0..other.width {
                self.set(x + col as i64, y + row as i64, other.get(col, row));
            }
        }
    }

    /// The PNG encoding of the canvas.
    pub fn to_png(&self) -> Vec<u8> {
        crate::png::encode_png(self.width, self.height, &self.pixels)
    }

    /// Writes the canvas as a PNG file.
    pub fn save(&self, path: &str) -> std::io::Result<()> {
        std::fs::write(path, self.to_png())
    }
}
