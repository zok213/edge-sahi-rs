//! Class-aware IoU matching and precision/recall/F1 evaluation helpers.

use crate::decode::Detection;

/// Summary metrics for evaluating predicted detections against ground-truth boxes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EvalSummary {
    /// Correctly matched predicted boxes.
    pub true_positives: usize,
    /// Unmatched predicted boxes.
    pub false_positives: usize,
    /// Unmatched ground-truth boxes.
    pub false_negatives: usize,
    /// `TP / (TP + FP)` in `[0.0, 1.0]`.
    pub precision: f32,
    /// `TP / (TP + FN)` in `[0.0, 1.0]`.
    pub recall: f32,
    /// Harmonic mean of precision and recall in `[0.0, 1.0]`.
    pub f1: f32,
}

/// Greedily matches predictions (sorted by descending score) to same-class ground-truth boxes
/// at or above `iou_threshold` (sanitized to `[0.0, 1.0]`, defaulting to `0.5` if non-finite).
///
/// Non-finite predictions and ground-truth boxes are ignored.
#[must_use]
pub fn evaluate_detections(
    preds: &[Detection],
    gts: &[Detection],
    iou_threshold: f32,
) -> EvalSummary {
    let thresh = if iou_threshold.is_finite() {
        iou_threshold.clamp(0.0, 1.0)
    } else {
        0.5
    };
    let finite_gts: Vec<Detection> = gts.iter().copied().filter(|g| g.bbox.is_finite()).collect();
    let mut sorted: Vec<Detection> = preds
        .iter()
        .copied()
        .filter(|p| p.score.is_finite() && p.bbox.is_finite())
        .collect();
    sorted.sort_unstable_by(|a, b| b.score.total_cmp(&a.score));

    let mut matched = vec![false; finite_gts.len()];
    let mut tp = 0_usize;
    let mut fp = 0_usize;

    for pred in &sorted {
        let mut best_gt: Option<usize> = None;
        let mut best_iou = thresh;

        for (i, gt) in finite_gts.iter().enumerate() {
            if matched[i] || gt.class_id != pred.class_id {
                continue;
            }
            let iou = pred.bbox.iou(&gt.bbox);
            if iou > 0.0
                && ((best_gt.is_none() && iou >= best_iou) || (best_gt.is_some() && iou > best_iou))
            {
                best_iou = iou;
                best_gt = Some(i);
            }
        }

        if let Some(gt_idx) = best_gt {
            matched[gt_idx] = true;
            tp += 1;
        } else {
            fp += 1;
        }
    }

    let fn_count = finite_gts.len().saturating_sub(tp);
    let precision = if tp + fp == 0 {
        0.0
    } else {
        tp as f32 / (tp + fp) as f32
    };
    let recall = if finite_gts.is_empty() {
        0.0
    } else {
        tp as f32 / finite_gts.len() as f32
    };
    let f1 = if precision + recall <= 0.0 {
        0.0
    } else {
        2.0 * precision * recall / (precision + recall)
    };

    EvalSummary {
        true_positives: tp,
        false_positives: fp,
        false_negatives: fn_count,
        precision,
        recall,
        f1,
    }
}

/// Computes single-class all-point interpolated Average Precision (AP) at `iou_threshold`.
///
/// Non-finite predictions/ground-truth boxes are ignored; non-finite `iou_threshold` falls back
/// to `0.5`. Returns `0.0` if there are no finite ground-truth boxes or predictions for `class_id`.
#[must_use]
pub fn average_precision(
    preds: &[Detection],
    gts: &[Detection],
    class_id: usize,
    iou_threshold: f32,
) -> f32 {
    let thresh = if iou_threshold.is_finite() {
        iou_threshold.clamp(0.0, 1.0)
    } else {
        0.5
    };
    let class_gts: Vec<Detection> = gts
        .iter()
        .copied()
        .filter(|g| g.class_id == class_id && g.bbox.is_finite())
        .collect();
    let mut class_preds: Vec<Detection> = preds
        .iter()
        .copied()
        .filter(|p| p.class_id == class_id && p.score.is_finite() && p.bbox.is_finite())
        .collect();
    if class_gts.is_empty() || class_preds.is_empty() {
        return 0.0;
    }

    class_preds.sort_unstable_by(|a, b| b.score.total_cmp(&a.score));
    let mut matched = vec![false; class_gts.len()];
    let mut tp_cum = 0_usize;
    let mut fp_cum = 0_usize;
    let mut recalls = Vec::with_capacity(class_preds.len() + 1);
    let mut precisions = Vec::with_capacity(class_preds.len() + 1);
    recalls.push(0.0_f32);
    precisions.push(1.0_f32);

    let total_gt = class_gts.len() as f32;
    for pred in &class_preds {
        let mut best_gt: Option<usize> = None;
        let mut best_iou = thresh;
        for (i, gt) in class_gts.iter().enumerate() {
            if matched[i] {
                continue;
            }
            let iou = pred.bbox.iou(&gt.bbox);
            if iou > 0.0
                && ((best_gt.is_none() && iou >= best_iou) || (best_gt.is_some() && iou > best_iou))
            {
                best_iou = iou;
                best_gt = Some(i);
            }
        }
        if let Some(idx) = best_gt {
            matched[idx] = true;
            tp_cum += 1;
        } else {
            fp_cum += 1;
        }
        recalls.push(tp_cum as f32 / total_gt);
        precisions.push(tp_cum as f32 / (tp_cum + fp_cum) as f32);
    }

    for i in (0..precisions.len() - 1).rev() {
        if precisions[i] < precisions[i + 1] {
            precisions[i] = precisions[i + 1];
        }
    }

    let mut ap = 0.0_f32;
    for i in 1..recalls.len() {
        ap += (recalls[i] - recalls[i - 1]) * precisions[i];
    }
    ap
}
