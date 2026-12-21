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
/// at or above `iou_threshold`.
#[must_use]
pub fn evaluate_detections(
    preds: &[Detection],
    gts: &[Detection],
    iou_threshold: f32,
) -> EvalSummary {
    let mut sorted = preds.to_vec();
    sorted.sort_unstable_by(|a, b| b.score.total_cmp(&a.score));

    let mut matched = vec![false; gts.len()];
    let mut tp = 0_usize;
    let mut fp = 0_usize;

    for pred in &sorted {
        let mut best_gt: Option<usize> = None;
        let mut best_iou = iou_threshold;

        for (i, gt) in gts.iter().enumerate() {
            if matched[i] || gt.class_id != pred.class_id {
                continue;
            }
            let iou = pred.bbox.iou(&gt.bbox);
            if iou >= best_iou {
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

    let fn_count = gts.len().saturating_sub(tp);
    let precision = if tp + fp == 0 {
        0.0
    } else {
        tp as f32 / (tp + fp) as f32
    };
    let recall = if gts.is_empty() {
        0.0
    } else {
        tp as f32 / gts.len() as f32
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
