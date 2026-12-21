//! Cross-tile post-processing: class-aware NMS and Weighted Boxes Fusion (WBF).

use crate::decode::{BBox, Detection};

/// Performs class-aware greedy Non-Maximum Suppression sorted by descending confidence.
#[must_use]
pub fn class_aware_nms(detections: &[Detection], iou_threshold: f32) -> Vec<Detection> {
    let mut sorted = detections.to_vec();
    sorted.sort_unstable_by(|a, b| b.score.total_cmp(&a.score));

    let mut kept: Vec<Detection> = Vec::with_capacity(sorted.len());
    for candidate in sorted {
        let suppressed = kept.iter().any(|k| {
            k.class_id == candidate.class_id && k.bbox.iou(&candidate.bbox) >= iou_threshold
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
    let mut sorted: Vec<Detection> = detections
        .iter()
        .copied()
        .filter(|d| d.score.is_finite() && d.score >= skip_box_threshold)
        .collect();
    sorted.sort_unstable_by(|a, b| b.score.total_cmp(&a.score));

    let mut clusters: Vec<Vec<Detection>> = Vec::new();
    let mut fused: Vec<Detection> = Vec::new();

    for det in sorted {
        let mut best_idx: Option<usize> = None;
        let mut best_iou = iou_threshold;

        for (i, rep) in fused.iter().enumerate() {
            if rep.class_id != det.class_id {
                continue;
            }
            let iou = rep.bbox.iou(&det.bbox);
            if iou >= best_iou {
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
    let mut weight_sum = 0.0_f32;
    let mut x1 = 0.0_f32;
    let mut y1 = 0.0_f32;
    let mut x2 = 0.0_f32;
    let mut y2 = 0.0_f32;
    let mut max_score = 0.0_f32;

    for m in members {
        weight_sum += m.score;
        x1 += m.bbox.x1 * m.score;
        y1 += m.bbox.y1 * m.score;
        x2 += m.bbox.x2 * m.score;
        y2 += m.bbox.y2 * m.score;
        if m.score > max_score {
            max_score = m.score;
        }
    }

    let inv = if weight_sum > 0.0 {
        1.0 / weight_sum
    } else {
        1.0
    };
    Detection {
        bbox: BBox {
            x1: x1 * inv,
            y1: y1 * inv,
            x2: x2 * inv,
            y2: y2 * inv,
        },
        score: max_score,
        class_id: members[0].class_id,
    }
}
