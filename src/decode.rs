//! Bounding box geometry and YOLO26/YOLOv8 flat-tensor decoders with tile-to-frame projection.

use crate::tiler::TileRect;

/// Axis-aligned bounding box in pixel coordinates `(x1, y1, x2, y2)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BBox {
    /// Left edge.
    pub x1: f32,
    /// Top edge.
    pub y1: f32,
    /// Right edge.
    pub x2: f32,
    /// Bottom edge.
    pub y2: f32,
}

impl BBox {
    /// Returns `true` when all four coordinates are finite numbers.
    #[must_use]
    pub fn is_finite(&self) -> bool {
        self.x1.is_finite() && self.y1.is_finite() && self.x2.is_finite() && self.y2.is_finite()
    }

    /// Non-negative box area in square pixels.
    #[must_use]
    pub fn area(&self) -> f32 {
        (self.x2 - self.x1).max(0.0) * (self.y2 - self.y1).max(0.0)
    }

    /// Intersection-over-Union with another box in `[0.0, 1.0]`.
    #[must_use]
    pub fn iou(&self, other: &Self) -> f32 {
        let ix = (self.x2.min(other.x2) - self.x1.max(other.x1)).max(0.0);
        let iy = (self.y2.min(other.y2) - self.y1.max(other.y1)).max(0.0);
        let inter = ix * iy;
        let union = self.area() + other.area() - inter;
        if union <= 0.0 { 0.0 } else { inter / union }
    }
}

/// A single object detection projected into full-frame pixel coordinates.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Detection {
    /// Box in full-frame pixel space.
    pub bbox: BBox,
    /// Confidence score in `[0.0, 1.0]`.
    pub score: f32,
    /// Predicted class index.
    pub class_id: usize,
}

/// Decodes YOLO26's default end-to-end (NMS-free) flat `[N, 6]` tensor
/// `(x1, y1, x2, y2, score, class_id)` from `input_size` coordinates into full-frame space.
#[must_use]
pub fn decode_yolo26_end2end(
    flat_nx6: &[f32],
    num_rows: usize,
    input_size: (u32, u32),
    tile: TileRect,
    conf_threshold: f32,
) -> Vec<Detection> {
    if tile.width == 0
        || tile.height == 0
        || input_size.0 == 0
        || input_size.1 == 0
        || !conf_threshold.is_finite()
        || flat_nx6.len() < num_rows.saturating_mul(6)
    {
        return Vec::new();
    }

    let sx = tile.width as f32 / input_size.0 as f32;
    let sy = tile.height as f32 / input_size.1 as f32;
    let ox = tile.x as f32;
    let oy = tile.y as f32;

    let mut out = Vec::new();
    for &row in flat_nx6.as_chunks::<6>().0.iter().take(num_rows) {
        let [x1, y1, x2, y2, score, cls_f] = row;
        if !x1.is_finite()
            || !y1.is_finite()
            || !x2.is_finite()
            || !y2.is_finite()
            || !score.is_finite()
            || score < conf_threshold
            || !cls_f.is_finite()
            || cls_f < 0.0
        {
            continue;
        }
        let bbox = BBox {
            x1: ox + x1 * sx,
            y1: oy + y1 * sy,
            x2: ox + x2 * sx,
            y2: oy + y2 * sy,
        };
        if !bbox.is_finite() || bbox.area() <= 0.0 {
            continue;
        }
        out.push(Detection {
            bbox,
            score,
            class_id: cls_f.round() as usize,
        });
    }
    out
}

/// Decodes standard YOLOv8/11/12 flat channel-major `[4 + num_classes, num_anchors]` tensors
/// `(xc, yc, w, h, class_probs...)` from `input_size` coordinates into full-frame space.
#[must_use]
pub fn decode_yolo_standard(
    flat_cxn: &[f32],
    num_classes: usize,
    num_anchors: usize,
    input_size: (u32, u32),
    tile: TileRect,
    conf_threshold: f32,
) -> Vec<Detection> {
    let channels = 4_usize.saturating_add(num_classes);
    if num_classes == 0
        || num_anchors == 0
        || tile.width == 0
        || tile.height == 0
        || input_size.0 == 0
        || input_size.1 == 0
        || !conf_threshold.is_finite()
        || flat_cxn.len() < channels.saturating_mul(num_anchors)
    {
        return Vec::new();
    }

    let sx = tile.width as f32 / input_size.0 as f32;
    let sy = tile.height as f32 / input_size.1 as f32;
    let ox = tile.x as f32;
    let oy = tile.y as f32;

    let mut out = Vec::new();
    for a in 0..num_anchors {
        let mut best_cls = 0_usize;
        let mut best_score = f32::NEG_INFINITY;
        for c in 0..num_classes {
            let p = flat_cxn[(4 + c) * num_anchors + a];
            if p > best_score {
                best_score = p;
                best_cls = c;
            }
        }
        if !best_score.is_finite() || best_score < conf_threshold {
            continue;
        }

        let raw_xc = flat_cxn[a];
        let raw_yc = flat_cxn[num_anchors + a];
        let raw_w = flat_cxn[2 * num_anchors + a];
        let raw_h = flat_cxn[3 * num_anchors + a];
        if !raw_xc.is_finite() || !raw_yc.is_finite() || !raw_w.is_finite() || !raw_h.is_finite() {
            continue;
        }
        let xc = raw_xc * sx;
        let yc = raw_yc * sy;
        let w = raw_w * sx;
        let h = raw_h * sy;
        let bbox = BBox {
            x1: ox + xc - w * 0.5,
            y1: oy + yc - h * 0.5,
            x2: ox + xc + w * 0.5,
            y2: oy + yc + h * 0.5,
        };
        if !bbox.is_finite() || bbox.area() <= 0.0 {
            continue;
        }
        out.push(Detection {
            bbox,
            score: best_score,
            class_id: best_cls,
        });
    }
    out
}
