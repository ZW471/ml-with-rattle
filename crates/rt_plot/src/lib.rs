//! rt_plot: a minimal matplotlib. A raster canvas with lines, rectangles and bitmap text; a line plot
//! with axes, ticks and a legend; a grid of grayscale images; and a PNG encoder to write them out.
//!
//! ```
//! let mut plot = rt_plot::LinePlot::new(640, 400);
//! plot.set_title("training loss").set_labels("step", "loss");
//! plot.add_series(&steps, &losses, rt_plot::Rgb(31, 119, 180), "train");
//! plot.render().save("outputs/loss.png").unwrap();
//! ```

pub mod canvas;
pub mod figure;
pub mod font;
pub mod png;

pub use canvas::{Canvas, Rgb};
pub use figure::{fmt_num, image_grid, ImageGrid, LinePlot};
pub use png::encode_png;

#[cfg(test)]
mod tests;
