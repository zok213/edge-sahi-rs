//! Tile planning, altitude-adaptive sizing, and RGB buffer cropping for fixed-tensor Edge NPUs.

/// A pixel-space rectangular tile within a full camera frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TileRect {
    /// Top-left X coordinate in pixels.
    pub x: u32,
    /// Top-left Y coordinate in pixels.
    pub y: u32,
    /// Tile width in pixels.
    pub width: u32,
    /// Tile height in pixels.
    pub height: u32,
}

/// Configuration for slicing a frame into overlapping tiles.
#[derive(Debug, Clone, Copy)]
pub struct TileConfig {
    /// Full frame width in pixels.
    pub frame_width: u32,
    /// Full frame height in pixels.
    pub frame_height: u32,
    /// Target tile width in pixels.
    pub tile_width: u32,
    /// Target tile height in pixels.
    pub tile_height: u32,
    /// Fractional overlap between neighboring tiles, clamped to `[0.0, 0.75]`.
    pub overlap_ratio: f32,
}

/// Computes an NPU-aligned (multiple of 32) square tile size adapted to UAV barometric altitude.
///
/// Higher altitude shrinks the projected pixel size of ground targets, so smaller tiles preserve
/// effective spatial resolution without increasing the NPU input tensor size.
#[must_use]
pub fn altitude_adaptive_tile_size(
    altitude_meters: f32,
    base_tile: u32,
    min_tile: u32,
    max_tile: u32,
) -> u32 {
    let lo = min_tile.max(32).div_ceil(32).saturating_mul(32);
    let hi = ((max_tile / 32) * 32).max(lo);
    let scale = if !altitude_meters.is_finite() || altitude_meters <= 0.0 {
        1.0
    } else {
        (30.0 / altitude_meters).clamp(0.5, 1.5)
    };
    let raw = (base_tile as f32 * scale)
        .round()
        .max(lo as f32)
        .min(hi as f32) as u32;
    let aligned = ((raw + 16) / 32) * 32;
    aligned.clamp(lo, hi)
}

/// Generates overlapping tile coordinates that guarantee full coverage of the frame while clamping
/// boundary tiles strictly inside `[0, frame_width] x [0, frame_height]`.
#[must_use]
pub fn plan_tiles(cfg: &TileConfig) -> Vec<TileRect> {
    if cfg.frame_width == 0 || cfg.frame_height == 0 || cfg.tile_width == 0 || cfg.tile_height == 0
    {
        return Vec::new();
    }

    let tw = cfg.tile_width.min(cfg.frame_width);
    let th = cfg.tile_height.min(cfg.frame_height);
    let overlap = if cfg.overlap_ratio.is_finite() {
        cfg.overlap_ratio.clamp(0.0, 0.75)
    } else {
        0.0
    };

    let xs = axis_starts(cfg.frame_width, tw, overlap);
    let ys = axis_starts(cfg.frame_height, th, overlap);

    let mut tiles = Vec::with_capacity(xs.len() * ys.len());
    for &y in &ys {
        for &x in &xs {
            tiles.push(TileRect {
                x,
                y,
                width: tw,
                height: th,
            });
        }
    }
    tiles
}

fn axis_starts(frame_len: u32, tile_len: u32, overlap: f32) -> Vec<u32> {
    if tile_len >= frame_len {
        return vec![0];
    }
    let step = ((tile_len as f32) * (1.0 - overlap)).floor().max(1.0) as u32;
    let max_start = frame_len - tile_len;
    let mut starts = Vec::new();
    let mut pos = 0_u32;

    loop {
        if pos >= max_start {
            if starts.last().copied() != Some(max_start) {
                starts.push(max_start);
            }
            break;
        }
        starts.push(pos);
        pos = pos.saturating_add(step);
    }

    starts
}

/// Copies a rectangular RGB sub-image (`H x W x 3`, packed `u8`) out of `frame_rgb` into `out`,
/// reusing `out`'s existing heap capacity across tiles.
///
/// Clears `out` and returns `false` if `frame_rgb` is shorter than required or `tile` lies outside bounds.
pub fn crop_rgb_tile_into(
    frame_rgb: &[u8],
    frame_width: u32,
    frame_height: u32,
    tile: TileRect,
    out: &mut Vec<u8>,
) -> bool {
    out.clear();
    let channels = 3_usize;
    let fw = frame_width as usize;
    let fh = frame_height as usize;
    let expected = fw.saturating_mul(fh).saturating_mul(channels);
    if frame_rgb.len() < expected
        || tile.width == 0
        || tile.height == 0
        || tile.x.saturating_add(tile.width) > frame_width
        || tile.y.saturating_add(tile.height) > frame_height
    {
        return false;
    }

    let row_bytes = (tile.width as usize) * channels;
    let total_bytes = row_bytes.saturating_mul(tile.height as usize);
    out.reserve(total_bytes);
    for dy in 0..(tile.height as usize) {
        let src_row = (tile.y as usize) + dy;
        let src_start = (src_row * fw + (tile.x as usize)) * channels;
        out.extend_from_slice(&frame_rgb[src_start..src_start + row_bytes]);
    }
    true
}

/// Copies a rectangular RGB sub-image (`H x W x 3`, packed `u8`) out of `frame_rgb`.
///
/// Returns an empty vector if `frame_rgb` is shorter than required or `tile` lies outside bounds.
#[must_use]
pub fn crop_rgb_tile(
    frame_rgb: &[u8],
    frame_width: u32,
    frame_height: u32,
    tile: TileRect,
) -> Vec<u8> {
    let mut out = Vec::new();
    let _ = crop_rgb_tile_into(frame_rgb, frame_width, frame_height, tile, &mut out);
    out
}
