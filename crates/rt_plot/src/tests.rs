use super::*;

fn eq_bytes(a: &[u8], b: &[u8]) -> bool {
    a.len() == b.len() && a.iter().zip(b.iter()).all(|(x, y)| x == y)
}

#[test]
fn crc32_matches_the_reference_value() {
    // The CRC-32 of "123456789" is the standard check value.
    assert_eq!(png::crc32(b"123456789"), 0xCBF4_3926);
    assert_eq!(png::crc32(b""), 0);
}

#[test]
fn adler32_matches_the_reference_value() {
    // zlib's own example.
    assert_eq!(png::adler32(b"Wikipedia"), 0x11E6_0398);
}

#[test]
fn png_has_signature_and_chunks() {
    let canvas = Canvas::new(3, 2, Rgb(10, 20, 30));
    let png = canvas.to_png();
    assert!(eq_bytes(&png[0..8], &[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]));
    assert!(eq_bytes(&png[12..16], b"IHDR"));
    let end = png.len();
    assert!(eq_bytes(&png[end - 8..end - 4], b"IEND"));
    // IHDR: width 3, height 2.
    assert!(eq_bytes(&png[16..24], &[0, 0, 0, 3, 0, 0, 0, 2]));
}

#[test]
fn zlib_stored_round_trip_structure() {
    let raw: Vec<u8> = (0..70000u32).map(|i| (i % 251) as u8).collect();
    let stream = png::zlib_stored(&raw);
    assert_eq!(stream[0], 0x78);
    assert_eq!(stream[1], 0x01);
    // First block: not final, length 65535.
    assert_eq!(stream[2], 0);
    assert!(eq_bytes(&stream[3..7], &[0xFF, 0xFF, 0x00, 0x00]));
    // Second block header follows the first block's data.
    let second = 7 + 65535;
    assert_eq!(stream[second], 1);
    let len = u16::from_le_bytes([stream[second + 1], stream[second + 2]]) as usize;
    assert_eq!(len, 70000 - 65535);
    assert_eq!(stream.len(), 2 + 5 + 65535 + 5 + len + 4);
}

#[test]
fn drawing_stays_inside_the_canvas() {
    let mut canvas = Canvas::new(10, 10, Rgb::WHITE);
    canvas.line(-5, -5, 20, 20, Rgb::BLACK);
    canvas.fill_rect(8, 8, 10, 10, Rgb::BLACK);
    canvas.text(-3, -3, "Hi", Rgb::BLACK, 1);
    assert_eq!(canvas.get(0, 0), Rgb::BLACK);
    assert_eq!(canvas.get(9, 9), Rgb::BLACK);
    assert_eq!(canvas.get(0, 9), Rgb::WHITE);
}

#[test]
fn numbers_format_compactly() {
    assert_eq!(fmt_num(0.5, 2), "0.50");
    assert_eq!(fmt_num(-3.14159, 3), "-3.142");
    assert_eq!(fmt_num(12.0, 0), "12");
    assert_eq!(fmt_num(0.0, 1), "0.0");
    assert_eq!(fmt_num(1.5e-5, 2), "1.50e-5");
    assert_eq!(fmt_num(2.5e7, 2), "2.50e7");
    assert_eq!(figure::nice_step(10.0, 5), 2.0);
    assert_eq!(figure::nice_step(0.73, 5), 0.2);
}

#[test]
fn line_plot_and_image_grid_render() {
    let xs: Vec<f32> = (0..100).map(|i| i as f32).collect();
    let ys: Vec<f32> = xs.iter().map(|x| (x * 0.1).sin() + 1.5).collect();
    let mut plot = LinePlot::new(640, 400);
    plot.set_title("test").set_labels("x", "y").add_series(&xs, &ys, Rgb::cycle(0), "sin");
    let canvas = plot.render();
    assert_eq!(canvas.width, 640);
    assert_eq!(canvas.height, 400);
    // Something was drawn in the series color.
    let mut found = false;
    for y in 0..canvas.height {
        for x in 0..canvas.width {
            if canvas.get(x, y) == Rgb::cycle(0) {
                found = true;
            }
        }
    }
    assert!(found);

    let images: Vec<f32> = (0..2 * 4 * 4).map(|i| (i % 16) as f32 / 15.0).collect();
    let labels = vec![String::from("a"), String::from("b")];
    let grid = image_grid(&images, 1, 2, 4, 4, 0.0, 1.0, Some(labels.as_slice()));
    assert!(grid.width > 16 && grid.height > 8);
}
