# The plotting API

Reference for `rt_plot`, a small raster plotting library: a `Canvas` of RGB bytes with drawing
primitives and a bitmap font, two figure builders (`LinePlot`, `ImageGrid`) that render onto a
canvas, and a PNG encoder. It has no dependencies and no global state. Signatures are copied from
`crates/rt_plot/src`; when this page and the source disagree, the source is right. The
machine-learning crates are in [`API_ML.md`](API_ML.md).

```rust
use rt_plot::{image_grid, Canvas, ImageGrid, LinePlot, Rgb};
```

The crate root re-exports `Canvas`, `Rgb`, `LinePlot`, `ImageGrid`, `image_grid`, `fmt_num` and
`encode_png`; the modules `canvas`, `figure`, `font` and `png` are public too.

## Coordinates

Pixels are addressed as `(x, y)` with the origin at the top-left corner, `x` to the right and `y`
down. Drawing functions take `i64` coordinates and clip silently: anything outside the canvas is
ignored, so negative positions are allowed.

## Rgb

```rust
pub struct Rgb(pub u8, pub u8, pub u8);
```

| Item | Meaning |
|---|---|
| `Rgb::WHITE`, `Rgb::BLACK`, `Rgb::GRAY` (128), `Rgb::LIGHT_GRAY` (220) | Constants. |
| `Rgb::cycle(index: usize) -> Rgb` | The ten colors of matplotlib's tab10 cycle, `index % 10`. Use `Rgb::cycle(k)` for series or class `k`. |
| `Rgb::gray(level: u8) -> Rgb` | A gray level. |

## Canvas

```rust
pub struct Canvas { pub width: usize, pub height: usize, pub pixels: Vec<u8> }
```

`pixels` is row-major, three bytes (R, G, B) per pixel, so pixel `(x, y)` starts at
`(y * width + x) * 3`.

| Function | Meaning |
|---|---|
| `Canvas::new(width: usize, height: usize, background: Rgb) -> Canvas` | A canvas filled with `background`. |
| `set(&mut self, x: i64, y: i64, color: Rgb)` | One pixel; outside the canvas it does nothing. |
| `get(&self, x: usize, y: usize) -> Rgb` | One pixel; black outside the canvas. |
| `line(&mut self, x0: i64, y0: i64, x1: i64, y1: i64, color: Rgb)` | A one-pixel Bresenham line, both ends included. |
| `thick_line(&mut self, x0, y0, x1, y1, thickness: i64, color)` | `thickness` parallel one-pixel lines, offset across the line's main direction. |
| `fill_rect(&mut self, x: i64, y: i64, w: i64, h: i64, color)` | A filled rectangle with top-left corner `(x, y)`. |
| `rect(&mut self, x, y, w, h, color)` | A one-pixel outline of the same rectangle. |
| `disc(&mut self, cx: i64, cy: i64, radius: i64, color)` | A filled disc (used for markers). |
| `text(&mut self, x: i64, y: i64, text: &str, color: Rgb, scale: i64)` | Text with its top-left corner at `(x, y)`; each font pixel is a `scale x scale` square. |
| `text_centered(&mut self, cx: i64, y, text, color, scale)` | Text centered horizontally on `cx`. |
| `text_right(&mut self, right: i64, y, text, color, scale)` | Text ending at `right`. |
| `Canvas::text_width(text: &str, scale: i64) -> i64` | `len * 6 * scale` (bytes, not characters). |
| `Canvas::text_height(scale: i64) -> i64` | `8 * scale`. |
| `blit_gray(&mut self, x, y, w: usize, h: usize, values: &[f32], lo: f32, hi: f32, scale: i64)` | Draws a `w x h` grayscale image, `lo` as black and `hi` as white (clamped), each value a `scale x scale` block. |
| `blit(&mut self, x: i64, y: i64, other: &Canvas)` | Copies `other` with its top-left corner at `(x, y)`, clipped. This is how figures are composed. |
| `to_png(&self) -> Vec<u8>` | The PNG file's bytes. |
| `save(&self, path: &str) -> std::io::Result<()>` | Writes the PNG file. |

```rust
let mut c = Canvas::new(320, 120, Rgb::WHITE);
c.rect(0, 0, 320, 120, Rgb::GRAY);
c.thick_line(20, 100, 300, 20, 3, Rgb::cycle(0));
c.disc(300, 20, 5, Rgb::cycle(3));
c.text_centered(160, 10, "hello, rattle", Rgb::BLACK, 2);
c.save("hello.png").unwrap();
```

## The font

`rt_plot::font` is a 5x8 bitmap font for printable ASCII (32..=126):

| Item | Meaning |
|---|---|
| `font::WIDTH = 5`, `font::HEIGHT = 8` | Glyph size in font pixels. |
| `font::ADVANCE = 6` | Distance between glyph starts (one blank column). |
| `font::glyph(byte: u8) -> [u8; 5]` | Five column bytes; bit `row` is set where that pixel is on, row 0 at the top. Characters outside the table draw as a filled box. |

There is one font at integer scales only (`scale` 1 is 8 pixels tall, 2 is 16). Text is drawn byte by
byte, so non-ASCII characters show as boxes. There is no rotated text, so the y-axis label of a
`LinePlot` is drawn horizontally above the axis.

## LinePlot

A plot of one or more series over shared axes, with automatic ranges, "nice" ticks (1, 2 or 5 times
a power of ten), light grid lines, a legend and titles. The setters return `&mut LinePlot`, so they
chain.

| Function | Meaning |
|---|---|
| `LinePlot::new(width: usize, height: usize) -> LinePlot` | An empty plot of that many pixels. At a width of 500 or more, text and lines are drawn at scale 2, below it at scale 1. |
| `set_title(&mut self, title: &str) -> &mut LinePlot` | Centered above the plot area. |
| `set_labels(&mut self, xlabel: &str, ylabel: &str) -> &mut LinePlot` | Axis labels: the x label below the tick labels, the y label at the top-left above the axis. |
| `set_y_range(&mut self, low: f32, high: f32) -> &mut LinePlot` | Fixes the y axis (no 5% padding) instead of fitting the data; points outside are clamped to the edge. |
| `set_log_y(&mut self, on: bool) -> &mut LinePlot` | Plots `log10(y)` and labels ticks with the original values; points with `y <= 0` are skipped. |
| `add_series(&mut self, xs: &[f32], ys: &[f32], color: Rgb, label: &str) -> &mut LinePlot` | A connected line. Non-finite points break the line. A single-point series draws a dot. |
| `add_scatter(&mut self, xs: &[f32], ys: &[f32], color: Rgb, label: &str) -> &mut LinePlot` | One dot per point (radius 1 or 2 pixels with the scale), no line. |
| `render(&self) -> Canvas` | Draws everything on a new white canvas of the plot's size. |

Details that matter:

- **Legend.** Drawn automatically in the top-right corner for every series with a non-empty label,
  in the order they were added. Pass `""` as the label to leave a series out; if no series has a
  label there is no legend.
- **Axes.** Only the y axis can be logarithmic and only the y range can be fixed; the x range always
  fits the data. The x and y ranges are shared by all series.
- **Number formatting.** Tick labels use `fmt_num(value: f32, decimals: usize) -> String` (fixed
  notation, scientific below 1e-4 or from 1e6 up), and log-axis labels use
  `figure::fmt_axis_value(value: f32) -> String` (three significant figures). `figure::nice_step(span: f32, target: usize) -> f32`,
  `figure::fmt_fixed` and `figure::fmt_sci` are public as well.
- `xs` and `ys` must have equal lengths (it panics otherwise) and are copied, so the plot owns its data.

A loss curve with a log y axis (from `examples/mnist_mlp`):

```rust
let mut plot = LinePlot::new(900, 500);
plot.set_title("mnist_mlp: cross-entropy loss").set_labels("step", "loss").set_log_y(true);
plot.add_series(&steps, &losses, Rgb::cycle(0), "train");
plot.render().save("outputs/loss.png").unwrap();
```

Two series on one axis, train and validation (from `examples/tiny_shakespeare`):

```rust
let mut plot = LinePlot::new(900, 500);
plot.set_title("next-character cross-entropy").set_labels("step", "loss");
plot.add_series(&loss_steps, &losses, Rgb::cycle(0), "train");
plot.add_series(&val_steps, &val_losses, Rgb::cycle(1), "validation");
plot.render().save("outputs/loss.png").unwrap();
```

A scatter plot colored by class, one series per class so the legend lists the classes (from
`examples/mnist_ae`, where `latents` holds `[n, 2]` points and `labels` the digits):

```rust
let mut plot = LinePlot::new(900, 900);
plot.set_title("2-d latent space of the test set").set_labels("z1", "z2");
for digit in 0..10usize {
    let mut xs = Vec::new();
    let mut ys = Vec::new();
    for i in 0..n {
        if labels[i] as usize == digit {
            xs.push(latents[2 * i]);
            ys.push(latents[2 * i + 1]);
        }
    }
    plot.add_scatter(&xs, &ys, Rgb::cycle(digit), &format!("{}", digit));
}
plot.render().save("outputs/latent.png").unwrap();
```

## ImageGrid

A grid of grayscale images of one size, with an optional label under each image and an optional
title. All fields are public and are set directly; there are no setter methods.

```rust
pub struct ImageGrid {
    pub rows: usize, pub cols: usize,
    pub image_h: usize, pub image_w: usize,
    pub scale: usize,   // screen pixels per image pixel, default 2
    pub gap: usize,     // pixels between images, default 4
    pub low: f32,       // the value shown as black, default 0.0
    pub high: f32,      // the value shown as white, default 1.0
    pub title: String,  // drawn at scale 2 above the grid, default empty
}
```

| Function | Meaning |
|---|---|
| `ImageGrid::new(rows, cols, image_h, image_w) -> ImageGrid` | Defaults as above. |
| `render(&self, images: &[f32], labels: Option<&[String]>) -> Canvas` | `images` holds `rows * cols` images back to back, each `image_h * image_w` values, filled row by row. Missing images are left blank; a label is drawn under image `i` when `i < labels.len()`. The canvas size follows from the grid. |
| `image_grid(images: &[f32], rows, cols, image_h, image_w, low: f32, high: f32, labels: Option<&[String]>) -> Canvas` | One-call form with the default scale, gap and no title. |

Values are clamped to `[low, high]`, so MNIST batches from `rt_data` (scaled to [-1, 1]) use
`low = -1.0, high = 1.0`.

```rust
// Originals above reconstructions, labelled (from examples/mnist_ae).
let canvas = image_grid(&images, 2, 10, 28, 28, -1.0, 1.0, Some(labels.as_slice()));
canvas.save("outputs/reconstructions.png").unwrap();

// A titled grid of generated samples, one row per class (from examples/mnist_flow).
let mut grid = ImageGrid::new(10, 10, 28, 28);
grid.low = -1.0;
grid.high = 1.0;
grid.title = format!("{} Euler steps, guidance {}", steps, cfg_scale);
let samples = grid.render(&images, Some(names.as_slice()));
```

## Composing figures with blit

`render` returns an ordinary `Canvas`, so several figures are composed by creating a larger canvas and
blitting each panel into place. This is how `examples/mnist_flow` builds `hero.png` in `save_hero`:

```rust
let gap = 16usize;
let right_width = trajectory.width.max(500);
let mut plot = LinePlot::new(right_width, 300);
plot.set_title("training: flow-matching loss").set_labels("step", "mse").set_log_y(true);
plot.add_series(&steps, &losses, Rgb::cycle(0), "");          // no label, no legend
let curve = plot.render();
let height = samples.height.max(trajectory.height + gap + curve.height);
let mut hero = Canvas::new(samples.width + gap + right_width, height, Rgb::WHITE);
hero.blit(0, 0, &samples);
hero.blit((samples.width + gap) as i64, 0, &trajectory);
hero.blit((samples.width + gap) as i64, (trajectory.height + gap) as i64, &curve);
hero.save("outputs/hero.png").unwrap();
```

Text and lines can be drawn on top of a rendered figure in the same way, for example a caption with
`text_centered` after the blits.

## PNG output

`Canvas::save` and `Canvas::to_png` call `encode_png`, in `rt_plot::png`:

| Function | Meaning |
|---|---|
| `encode_png(width: usize, height: usize, rgb: &[u8]) -> Vec<u8>` | An 8-bit truecolor, non-interlaced PNG: signature, `IHDR`, one `IDAT`, `IEND`, each chunk with its CRC. Every row has filter type 0 (none). |
| `png::zlib_stored(raw: &[u8]) -> Vec<u8>` | A zlib stream of stored (uncompressed) deflate blocks of at most 65,535 bytes, with an Adler-32 trailer. |
| `png::crc32(bytes: &[u8]) -> u32`, `png::adler32(bytes: &[u8]) -> u32` | The checksums. |

The limitation: nothing is compressed. A file is about `3 * width * height` bytes plus a few bytes
per row and per 64 KiB, so a 900 x 500 plot is about 1.35 MB and the `mnist_flow` hero figure several
MB. Any PNG reader accepts the files; re-encode with an external tool (`optipng`, `pngcrush`, or an
image library) if size matters. Only RGB is written: there is no alpha channel and no grayscale or
palette mode.

## How the examples make their figures

| Example | Figures | Where |
|---|---|---|
| `examples/mnist_mlp/src/main.rs` | `loss.png` (log y), `accuracy.png` (train and test per epoch) | end of `main` |
| `examples/mnist_ae/src/main.rs` | `reconstructions.png` (`image_grid`, 2 rows with labels like `7` and `7'`), `latent.png` (`add_scatter` per digit), `manifold.png` (decoder outputs on a 12 x 12 grid of latent points, `image_grid` without labels), `loss.png` | the blocks after training |
| `examples/mnist_flow/src/main.rs` | `real.png` (a 10 x 10 grid of training digits), `samples_epoch_NN.png` and `samples_final*.png` (`save_samples`, titled `ImageGrid`), `trajectory.png` (`save_trajectory`, snapshots of the Euler integration), `loss.png` (`save_loss_plot`, raw loss and a 50-step running mean), `hero.png` (`save_hero`, three panels with `blit`) | the `save_*` functions |
| `examples/tiny_shakespeare/src/main.rs` | `loss.png` (train and validation) | end of `main` |
| `examples/bench/src/main.rs` | `gemm.png` (GFLOP/s against matrix size, CPU and CUDA, log y) | end of `main` |

The figures under `docs/images/` are copies of these outputs.
