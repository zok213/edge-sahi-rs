//! Cross-tile post-processing: class-aware NMS and Weighted Boxes Fusion (WBF).

use crate::decode::{BBox, Detection};

/// Performs class-aware greedy Non-Maximum Suppression sorted by descending confidence.
#[must_use]
pub fn class_aware_nms(detections: &[Detection], iou_threshold: f32) -> Vec<Detection> {
    let threshold = if iou_threshold.is_finite() {
        iou_threshold.clamp(0.0, 1.0)
    } else {
        0.5
    };
    let mut sorted: Vec<Detection> = detections
        .iter()
        .copied()
        .filter(|d| d.score.is_finite() && d.bbox.is_finite())
        .collect();
    sorted.sort_unstable_by(|a, b| b.score.total_cmp(&a.score));

    let mut kept: Vec<Detection> = Vec::with_capacity(sorted.len());
    for candidate in sorted {
        let suppressed = kept.iter().any(|k| {
            if k.class_id != candidate.class_id {
                return false;
            }
            let iou = k.bbox.iou(&candidate.bbox);
            iou > 0.0 && iou >= threshold
        });
        if !suppressed {
            kept.push(candidate);
        }
    }
    kept
}

/// Fuses overlapping detections across neighboring tiles using confidence-weighted box averaging.
///
/// Compared to greedy NMS, WBF retains sub-pixel boundary stability when a small object straddles
/// two overlapping SAHI tiles.
#[must_use]
pub fn weighted_boxes_fusion(
    detections: &[Detection],
    iou_threshold: f32,
    skip_box_threshold: f32,
) -> Vec<Detection> {
    let iou_thresh = if iou_threshold.is_finite() {
        iou_threshold.clamp(0.0, 1.0)
    } else {
        0.5
    };
    let skip_thresh = if skip_box_threshold.is_finite() {
        skip_box_threshold
    } else {
        0.0
    };
    let mut sorted: Vec<Detection> = detections
        .iter()
        .copied()
        .filter(|d| d.score.is_finite() && d.bbox.is_finite() && d.score >= skip_thresh)
        .collect();
    sorted.sort_unstable_by(|a, b| b.score.total_cmp(&a.score));

    let mut clusters: Vec<Vec<Detection>> = Vec::new();
    let mut fused: Vec<Detection> = Vec::new();

    for det in sorted {
        let mut best_idx: Option<usize> = None;
        let mut best_iou = iou_thresh;

        for (i, rep) in fused.iter().enumerate() {
            if rep.class_id != det.class_id {
                continue;
            }
            let iou = rep.bbox.iou(&det.bbox);
            if iou > 0.0
                && ((best_idx.is_none() && iou >= best_iou)
                    || (best_idx.is_some() && iou > best_iou))
            {
                best_iou = iou;
                best_idx = Some(i);
            }
        }

        if let Some(idx) = best_idx {
            clusters[idx].push(det);
            fused[idx] = recompute_cluster(&clusters[idx]);
        } else {
            clusters.push(vec![det]);
            fused.push(det);
        }
    }

    fused.sort_unstable_by(|a, b| b.score.total_cmp(&a.score));
    fused
}

fn recompute_cluster(members: &[Detection]) -> Detection {
    let mut weight_sum = 0.0_f64;
    let mut x1 = 0.0_f64;
    let mut y1 = 0.0_f64;
    let mut x2 = 0.0_f64;
    let mut y2 = 0.0_f64;
    let mut max_score = 0.0_f32;

    for m in members {
        let w = f64::from(m.score.max(0.0));
        weight_sum += w;
        x1 += f64::from(m.bbox.x1) * w;
        y1 += f64::from(m.bbox.y1) * w;
        x2 += f64::from(m.bbox.x2) * w;
        y2 += f64::from(m.bbox.y2) * w;
        if m.score > max_score {
            max_score = m.score;
        }
    }

    if weight_sum > 0.0 {
        let inv = 1.0 / weight_sum;
        return Detection {
            bbox: BBox {
                x1: (x1 * inv) as f32,
                y1: (y1 * inv) as f32,
                x2: (x2 * inv) as f32,
                y2: (y2 * inv) as f32,
            },
            score: max_score,
            class_id: members[0].class_id,
        };
    }

    let inv_len = 1.0 / (members.len().max(1) as f64);
    let (mut ux1, mut uy1, mut ux2, mut uy2) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    for m in members {
        ux1 += f64::from(m.bbox.x1);
        uy1 += f64::from(m.bbox.y1);
        ux2 += f64::from(m.bbox.x2);
        uy2 += f64::from(m.bbox.y2);
    }
    Detection {
        bbox: BBox {
            x1: (ux1 * inv_len) as f32,
            y1: (uy1 * inv_len) as f32,
            x2: (ux2 * inv_len) as f32,
            y2: (uy2 * inv_len) as f32,
        },
        score: max_score,
        class_id: members[0].class_id,
    }
}
