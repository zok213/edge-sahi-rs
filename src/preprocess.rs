//! Pure-Rust RGB bilinear resizing and planar NCHW `f32` normalization for NPU input tensors.

/// Bilinearly resizes a packed RGB (`H x W x 3`, `u8`) image into `(dst_w, dst_h)`, writing into
/// `out` and reusing its existing heap capacity across frames.
///
/// Clears `out` and returns `false` if dimensions are zero, overflow, or `src_rgb` is shorter than
/// `src_w * src_h * 3`.
pub fn resize_rgb_bilinear_into(
    src_rgb: &[u8],
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
    out: &mut Vec<u8>,
) -> bool {
    out.clear();
    let channels = 3_usize;
    let sw = src_w as usize;
    let sh = src_h as usize;
    let dw = dst_w as usize;
    let dh = dst_h as usize;
    let Some(src_len) = sw.checked_mul(sh).and_then(|p| p.checked_mul(channels)) else {
        return false;
    };
    let Some(dst_len) = dw.checked_mul(dh).and_then(|p| p.checked_mul(channels)) else {
        return false;
    };
    if sw == 0 || sh == 0 || dw == 0 || dh == 0 || src_rgb.len() < src_len {
        return false;
    }

    out.resize(dst_len, 0);
    let scale_x = if dw > 1 {
        (sw.saturating_sub(1)) as f32 / (dw - 1) as f32
    } else {
        0.0
    };
    let scale_y = if dh > 1 {
        (sh.saturating_sub(1)) as f32 / (dh - 1) as f32
    } else {
        0.0
    };

    for dy in 0..dh {
        let fy = dy as f32 * scale_y;
        let y0 = fy.floor() as usize;
        let y1 = (y0 + 1).min(sh - 1);
        let wy = fy - y0 as f32;

        for dx in 0..dw {
            let fx = dx as f32 * scale_x;
            let x0 = fx.floor() as usize;
            let x1 = (x0 + 1).min(sw - 1);
            let wx = fx - x0 as f32;

            let i00 = (y0 * sw + x0) * channels;
            let i10 = (y0 * sw + x1) * channels;
            let i01 = (y1 * sw + x0) * channels;
            let i11 = (y1 * sw + x1) * channels;
            let dst_idx = (dy * dw + dx) * channels;

            for c in 0..channels {
                let top =
                    f32::from(src_rgb[i00 + c]) * (1.0 - wx) + f32::from(src_rgb[i10 + c]) * wx;
                let bot =
                    f32::from(src_rgb[i01 + c]) * (1.0 - wx) + f32::from(src_rgb[i11 + c]) * wx;
                let val = top * (1.0 - wy) + bot * wy;
                out[dst_idx + c] = val.round().clamp(0.0, 255.0) as u8;
            }
        }
    }

    true
}

/// Bilinearly resizes a packed RGB (`H x W x 3`, `u8`) image into `(dst_w, dst_h)`.
///
/// Returns an empty vector if dimensions are zero or `src_rgb` is shorter than `src_w * src_h * 3`.
#[must_use]
pub fn resize_rgb_bilinear(
    src_rgb: &[u8],
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
) -> Vec<u8> {
    let mut out = Vec::new();
    let _ = resize_rgb_bilinear_into(src_rgb, src_w, src_h, dst_w, dst_h, &mut out);
    out
}

/// Converts a packed RGB (`H x W x 3`, `u8`) image into planar NCHW (`1 x 3 x H x W`, `f32`)
/// normalized to `[0.0, 1.0]`, reusing `out`'s existing heap capacity across frames.
///
/// Clears `out` and returns `false` if dimensions are zero, overflow, or `rgb` is shorter than
/// `width * height * 3`.
pub fn rgb_to_nchw_f32_into(rgb: &[u8], width: u32, height: u32, out: &mut Vec<f32>) -> bool {
    out.clear();
    let w = width as usize;
    let h = height as usize;
    let Some(plane) = w.checked_mul(h) else {
        return false;
    };
    let Some(total) = plane.checked_mul(3) else {
        return false;
    };
    if plane == 0 || rgb.len() < total {
        return false;
    }

    out.resize(total, 0.0);
    let inv = 1.0_f32 / 255.0_f32;
    for i in 0..plane {
        let base = i * 3;
        out[i] = f32::from(rgb[base]) * inv;
        out[plane + i] = f32::from(rgb[base + 1]) * inv;
        out[2 * plane + i] = f32::from(rgb[base + 2]) * inv;
    }
    true
}

/// Converts a packed RGB (`H x W x 3`, `u8`) image into planar NCHW (`1 x 3 x H x W`, `f32`)
/// normalized to `[0.0, 1.0]` for ONNX Runtime, Qualcomm QNN, or TensorRT inputs.
#[must_use]
pub fn rgb_to_nchw_f32(rgb: &[u8], width: u32, height: u32) -> Vec<f32> {
    let mut out = Vec::new();
    let _ = rgb_to_nchw_f32_into(rgb, width, height, &mut out);
    out
}
