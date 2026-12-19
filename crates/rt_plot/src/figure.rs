//! Figures: a line plot with axes, and a grid of grayscale images.

use crate::canvas::{Canvas, Rgb};

/// Formats a number compactly for tick labels and legends: fixed notation with `decimals` digits,
/// or scientific notation when the magnitude is extreme.
pub fn fmt_num(value: f32, decimals: usize) -> String {
    if !value.is_finite() {
        return if value.is_nan() { String::from("nan") } else if value > 0.0 { String::from("inf") } else { String::from("-inf") };
    }
    let magnitude = value.abs();
    if magnitude != 0.0 && (magnitude >= 1.0e6 || magnitude < 1.0e-4) {
        return fmt_sci(value);
    }
    fmt_fixed(value, decimals)
}

/// `value` with exactly `decimals` digits after the point, rounded half away from zero.
pub fn fmt_fixed(value: f32, decimals: usize) -> String {
    let decimals = decimals.min(9);
    let mut scale: f64 = 1.0;
    for _ in 0..decimals {
        scale *= 10.0;
    }
    let scaled = (value as f64 * scale).abs() + 0.5;
    let whole = scaled as u64;
    let mut digits = digits_of(whole);
    while digits.len() <= decimals {
        digits.insert(0, b'0');
    }
    let mut out = String::new();
    if value < 0.0 && whole != 0 {
        out.push('-');
    }
    let point = digits.len() - decimals;
    for (i, &d) in digits.iter().enumerate() {
        if i == point && decimals > 0 {
            out.push('.');
        }
        out.push(d as char);
    }
    out
}

/// `value` as `d.dde±x`, with two digits after the point.
pub fn fmt_sci(value: f32) -> String {
    if !value.is_finite() {
        return fmt_num(value, 2);
    }
    if value == 0.0 {
        return String::from("0");
    }
    let mut exponent: i32 = (value.abs() as f64).log10().floor() as i32;
    let mut mantissa = value.abs() as f64 / pow10(exponent);
    if mantissa >= 9.995 {
        mantissa /= 10.0;
        exponent += 1;
    }
    let mut out = String::new();
    if value < 0.0 {
        out.push('-');
    }
    out.push_str(&fmt_fixed(mantissa as f32, 2));
    out.push('e');
    if exponent < 0 {
        out.push('-');
    }
    let magnitude: u64 = if exponent < 0 { (-exponent) as u64 } else { exponent as u64 };
    for &d in digits_of(magnitude).iter() {
        out.push(d as char);
    }
    out
}

fn pow10(exponent: i32) -> f64 {
    let mut result: f64 = 1.0;
    if exponent >= 0 {
        for _ in 0..exponent {
            result *= 10.0;
        }
    } else {
        for _ in 0..-exponent {
            result /= 10.0;
        }
    }
    result
}

fn digits_of(mut value: u64) -> Vec<u8> {
    let mut digits = Vec::new();
    if value == 0 {
        digits.push(b'0');
    }
    while value > 0 {
        digits.insert(0, b'0' + (value % 10) as u8);
        value /= 10;
    }
    digits
}

/// A tick label for an axis value: plain digits with three significant figures in the ordinary range,
/// scientific notation outside it.
pub fn fmt_axis_value(value: f32) -> String {
    let magnitude = value.abs();
    if magnitude == 0.0 {
        return String::from("0");
    }
    if magnitude >= 1.0e-3 && magnitude < 1.0e5 {
        let exponent = (magnitude as f64).log10().floor() as i32;
        let decimals: usize = if exponent >= 2 { 0 } else { (2 - exponent) as usize };
        return fmt_fixed(value, if decimals > 5 { 5 } else { decimals });
    }
    fmt_sci(value)
}

/// A "nice" tick step for a range: 1, 2 or 5 times a power of ten, giving about `target` ticks.
pub fn nice_step(span: f32, target: usize) -> f32 {
    if !(span > 0.0) || !span.is_finite() {
        return 1.0;
    }
    let raw = span / target.max(1) as f32;
    let exponent = (raw as f64).log10().floor() as i32;
    let magnitude = pow10(exponent) as f32;
    let normalized = raw / magnitude;
    let factor = if normalized <= 1.0 {
        1.0
    } else if normalized <= 2.0 {
        2.0
    } else if normalized <= 5.0 {
        5.0
    } else {
        10.0
    };
    factor * magnitude
}

/// The decimals that tick labels at `step` need.
fn decimals_for(step: f32) -> usize {
    if step >= 1.0 {
        return 0;
    }
    let exponent = (step as f64).log10().floor();
    (-exponent) as usize
}

struct Series {
    xs: Vec<f32>,
    ys: Vec<f32>,
    color: Rgb,
    label: String,
    /// Draw dots instead of a connected line.
    markers: bool,
}

/// A line plot of one or more series over a shared x axis.
pub struct LinePlot {
    width: usize,
    height: usize,
    title: String,
    xlabel: String,
    ylabel: String,
    series: Vec<Series>,
    y_range: Option<(f32, f32)>,
    log_y: bool,
}

impl LinePlot {
    pub fn new(width: usize, height: usize) -> LinePlot {
        LinePlot {
            width,
            height,
            title: String::new(),
            xlabel: String::new(),
            ylabel: String::new(),
            series: Vec::new(),
            y_range: None,
            log_y: false,
        }
    }

    pub fn set_title(&mut self, title: &str) -> &mut LinePlot {
        self.title = String::from(title);
        self
    }

    pub fn set_labels(&mut self, xlabel: &str, ylabel: &str) -> &mut LinePlot {
        self.xlabel = String::from(xlabel);
        self.ylabel = String::from(ylabel);
        self
    }

    /// Fixes the y axis instead of fitting it to the data.
    pub fn set_y_range(&mut self, low: f32, high: f32) -> &mut LinePlot {
        self.y_range = Some((low, high));
        self
    }

    /// Plots log10(y) and labels the ticks with the original values.
    pub fn set_log_y(&mut self, on: bool) -> &mut LinePlot {
        self.log_y = on;
        self
    }

    /// Adds a series. `xs` and `ys` must have the same length; non-finite points are skipped.
    pub fn add_series(&mut self, xs: &[f32], ys: &[f32], color: Rgb, label: &str) -> &mut LinePlot {
        assert!(xs.len() == ys.len(), "a series needs as many x as y values");
        self.series.push(Series { xs: xs.to_vec(), ys: ys.to_vec(), color, label: String::from(label), markers: false });
        self
    }

    /// Adds a scatter series: one dot per point, no connecting line.
    pub fn add_scatter(&mut self, xs: &[f32], ys: &[f32], color: Rgb, label: &str) -> &mut LinePlot {
        assert!(xs.len() == ys.len(), "a series needs as many x as y values");
        self.series.push(Series { xs: xs.to_vec(), ys: ys.to_vec(), color, label: String::from(label), markers: true });
        self
    }

    fn transform_y(&self, y: f32) -> f32 {
        if self.log_y {
            if y > 0.0 { y.log10() } else { f32::NAN }
        } else {
            y
        }
    }

    /// Renders the plot onto a new canvas.
    pub fn render(&self) -> Canvas {
        let mut canvas = Canvas::new(self.width, self.height, Rgb::WHITE);
        let scale: i64 = if self.width >= 500 { 2 } else { 1 };
        let text_h = Canvas::text_height(scale);
        let left: i64 = 12 * scale + 7 * 6 * scale;
        let right: i64 = self.width as i64 - 16 * scale;
        let top: i64 = if self.title.is_empty() { 12 * scale } else { text_h + 16 * scale };
        let bottom: i64 = self.height as i64 - (2 * text_h + 14 * scale);
        let plot_w = (right - left).max(1);
        let plot_h = (bottom - top).max(1);

        // Data ranges.
        let mut x_min = f32::INFINITY;
        let mut x_max = f32::NEG_INFINITY;
        let mut y_min = f32::INFINITY;
        let mut y_max = f32::NEG_INFINITY;
        for series in &self.series {
            for i in 0..series.xs.len() {
                let x = series.xs[i];
                let y = self.transform_y(series.ys[i]);
                if x.is_finite() && y.is_finite() {
                    x_min = x_min.min(x);
                    x_max = x_max.max(x);
                    y_min = y_min.min(y);
                    y_max = y_max.max(y);
                }
            }
        }
        if let Some((low, high)) = self.y_range {
            y_min = self.transform_y(low);
            y_max = self.transform_y(high);
        }
        if !x_min.is_finite() {
            x_min = 0.0;
            x_max = 1.0;
        }
        if !y_min.is_finite() {
            y_min = 0.0;
            y_max = 1.0;
        }
        if x_max <= x_min {
            x_max = x_min + 1.0;
        }
        if y_max <= y_min {
            y_max = y_min + 1.0;
        }
        if self.y_range.is_none() {
            let pad = (y_max - y_min) * 0.05;
            y_min -= pad;
            y_max += pad;
        }

        let to_px = |x: f32| -> i64 { left + ((x - x_min) / (x_max - x_min) * plot_w as f32) as i64 };
        let to_py = |y: f32| -> i64 { bottom - ((y - y_min) / (y_max - y_min) * plot_h as f32) as i64 };

        // Grid and ticks.
        let x_step = nice_step(x_max - x_min, 6);
        let y_step = nice_step(y_max - y_min, 5);
        let x_decimals = decimals_for(x_step);
        let y_decimals = decimals_for(y_step);
        let mut tick = (x_min / x_step).ceil() * x_step;
        let mut ticks_drawn: usize = 0;
        while tick <= x_max + x_step * 1e-3 && ticks_drawn < 100 {
            ticks_drawn += 1;
            let px = to_px(tick);
            canvas.line(px, top, px, bottom, Rgb::LIGHT_GRAY);
            canvas.line(px, bottom, px, bottom + 4 * scale, Rgb::BLACK);
            let label = fmt_num(tick, x_decimals);
            canvas.text_centered(px, bottom + 6 * scale, &label, Rgb::BLACK, scale);
            tick += x_step;
        }
        let mut tick = (y_min / y_step).ceil() * y_step;
        let mut ticks_drawn: usize = 0;
        while tick <= y_max + y_step * 1e-3 && ticks_drawn < 100 {
            ticks_drawn += 1;
            let py = to_py(tick);
            canvas.line(left, py, right, py, Rgb::LIGHT_GRAY);
            canvas.line(left - 4 * scale, py, left, py, Rgb::BLACK);
            let label = if self.log_y { fmt_axis_value(10.0f64.powf(tick as f64) as f32) } else { fmt_num(tick, y_decimals) };
            canvas.text_right(left - 6 * scale, py - text_h / 2, &label, Rgb::BLACK, scale);
            tick += y_step;
        }
        canvas.rect(left, top, plot_w + 1, plot_h + 1, Rgb::BLACK);

        // Series.
        for series in &self.series {
            let mut previous: Option<(i64, i64)> = None;
            for i in 0..series.xs.len() {
                let x = series.xs[i];
                let y = self.transform_y(series.ys[i]);
                if !(x.is_finite() && y.is_finite()) {
                    previous = None;
                    continue;
                }
                let point = (to_px(x), to_py(y).max(top).min(bottom));
                if series.markers {
                    canvas.disc(point.0, point.1, scale, series.color);
                    continue;
                }
                if let Some((px, py)) = previous {
                    canvas.thick_line(px, py, point.0, point.1, scale, series.color);
                } else if series.xs.len() == 1 {
                    canvas.disc(point.0, point.1, 2 * scale, series.color);
                }
                previous = Some(point);
            }
        }

        // Legend, top right, for the series that have labels.
        let mut labeled: Vec<&Series> = Vec::new();
        for series in self.series.iter() {
            if !series.label.is_empty() {
                labeled.push(series);
            }
        }
        if !labeled.is_empty() {
            let mut widest: i64 = 0;
            for series in labeled.iter() {
                widest = widest.max(Canvas::text_width(&series.label, scale));
            }
            let box_w = widest + 26 * scale;
            let box_h = labeled.len() as i64 * (text_h + 4 * scale) + 6 * scale;
            let x0 = right - box_w - 6 * scale;
            let y0 = top + 6 * scale;
            canvas.fill_rect(x0, y0, box_w, box_h, Rgb::WHITE);
            canvas.rect(x0, y0, box_w, box_h, Rgb::GRAY);
            for (i, series) in labeled.iter().enumerate() {
                let y = y0 + 3 * scale + i as i64 * (text_h + 4 * scale);
                canvas.thick_line(x0 + 4 * scale, y + text_h / 2, x0 + 18 * scale, y + text_h / 2, scale, series.color);
                canvas.text(x0 + 22 * scale, y, &series.label, Rgb::BLACK, scale);
            }
        }

        // Titles.
        if !self.title.is_empty() {
            canvas.text_centered((left + right) / 2, 6 * scale, &self.title, Rgb::BLACK, scale);
        }
        if !self.xlabel.is_empty() {
            canvas.text_centered((left + right) / 2, bottom + 8 * scale + text_h, &self.xlabel, Rgb::BLACK, scale);
        }
        if !self.ylabel.is_empty() {
            canvas.text(4 * scale, top - text_h - 2 * scale, &self.ylabel, Rgb::BLACK, scale);
        }
        canvas
    }
}

/// A grid of grayscale images of one size.
pub struct ImageGrid {
    pub rows: usize,
    pub cols: usize,
    pub image_h: usize,
    pub image_w: usize,
    /// Pixels per image pixel.
    pub scale: usize,
    /// Pixels between images.
    pub gap: usize,
    /// The value shown as black, and as white.
    pub low: f32,
    pub high: f32,
    pub title: String,
}

impl ImageGrid {
    pub fn new(rows: usize, cols: usize, image_h: usize, image_w: usize) -> ImageGrid {
        ImageGrid { rows, cols, image_h, image_w, scale: 2, gap: 4, low: 0.0, high: 1.0, title: String::new() }
    }

    /// Renders `images` (row-major, `rows * cols` of them, each `image_h * image_w` values) with an
    /// optional label under each. Missing images are left blank.
    pub fn render(&self, images: &[f32], labels: Option<&[String]>) -> Canvas {
        let scale = self.scale as i64;
        let text_scale: i64 = 1;
        let label_h: i64 = if labels.is_some() { Canvas::text_height(text_scale) + 2 } else { 0 };
        let cell_w = self.image_w as i64 * scale;
        let cell_h = self.image_h as i64 * scale;
        let gap = self.gap as i64;
        let top: i64 = if self.title.is_empty() { gap } else { Canvas::text_height(2) + 2 * gap };
        let width = gap + self.cols as i64 * (cell_w + gap);
        let height = top + self.rows as i64 * (cell_h + label_h + gap);
        let mut canvas = Canvas::new(width as usize, height as usize, Rgb::WHITE);
        if !self.title.is_empty() {
            canvas.text_centered(width / 2, gap, &self.title, Rgb::BLACK, 2);
        }
        let per_image = self.image_h * self.image_w;
        for index in 0..self.rows * self.cols {
            if (index + 1) * per_image > images.len() {
                break;
            }
            let r = (index / self.cols) as i64;
            let c = (index % self.cols) as i64;
            let x = gap + c * (cell_w + gap);
            let y = top + r * (cell_h + label_h + gap);
            canvas.blit_gray(x, y, self.image_w, self.image_h, &images[index * per_image..(index + 1) * per_image], self.low, self.high, scale);
            if let Some(labels) = labels {
                if index < labels.len() {
                    canvas.text_centered(x + cell_w / 2, y + cell_h + 1, &labels[index], Rgb::BLACK, text_scale);
                }
            }
        }
        canvas
    }
}

/// Renders a grid of `rows * cols` images in one call, with values in [low, high].
pub fn image_grid(images: &[f32], rows: usize, cols: usize, image_h: usize, image_w: usize, low: f32, high: f32, labels: Option<&[String]>) -> Canvas {
    let mut grid = ImageGrid::new(rows, cols, image_h, image_w);
    grid.low = low;
    grid.high = high;
    grid.render(images, labels)
}
