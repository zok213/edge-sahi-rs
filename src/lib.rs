//! Zero-dependency Rust SAHI tiling, YOLO26/YOLOv8 decoding, and Weighted Boxes Fusion engine
//! for fixed-tensor Edge NPUs (Hailo, Qualcomm QNN, Rockchip RKNN, and NVIDIA Jetson).

#![forbid(unsafe_code)]

pub mod backend;
pub mod batch;
pub mod decode;
pub mod fusion;
pub mod metrics;
pub mod preprocess;
pub mod tiler;

pub use backend::{MockNpuBackend, NpuBackend, SahiEngine};
pub use batch::{TileBatch, schedule_batches};
pub use decode::{BBox, Detection, decode_yolo_standard, decode_yolo26_end2end};
pub use fusion::{class_aware_nms, weighted_boxes_fusion};
pub use metrics::{EvalSummary, average_precision, evaluate_detections};
pub use preprocess::{
    resize_rgb_bilinear, resize_rgb_bilinear_into, rgb_to_nchw_f32, rgb_to_nchw_f32_into,
};
pub use tiler::{
    TileConfig, TileRect, altitude_adaptive_tile_size, crop_rgb_tile, crop_rgb_tile_into,
    plan_tiles,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plan_tiles_covers_4k_edges_cleanly() {
        let cfg = TileConfig {
            frame_width: 3840,
            frame_height: 2160,
            tile_width: 640,
            tile_height: 640,
            overlap_ratio: 0.2,
        };
        let tiles = plan_tiles(&cfg);
        assert!(!tiles.is_empty());
        assert!(tiles.iter().all(|t| t.x + t.width <= cfg.frame_width));
        assert!(tiles.iter().all(|t| t.y + t.height <= cfg.frame_height));
        assert!(tiles.iter().any(|t| t.x + t.width == cfg.frame_width));
        assert!(tiles.iter().any(|t| t.y + t.height == cfg.frame_height));
    }

    #[test]
    fn plan_tiles_handles_degenerate_sizes() {
        let cfg = TileConfig {
            frame_width: 0,
            frame_height: 480,
            tile_width: 640,
            tile_height: 640,
            overlap_ratio: 0.2,
        };
        assert!(plan_tiles(&cfg).is_empty());
    }

    #[test]
    fn altitude_adaptive_tile_aligns_to_32() {
        let low = altitude_adaptive_tile_size(20.0, 640, 320, 960);
        let high = altitude_adaptive_tile_size(90.0, 640, 320, 960);
        assert_eq!(low % 32, 0);
        assert_eq!(high % 32, 0);
        assert!(high < low);
    }

    #[test]
    fn crop_rgb_tile_extracts_exact_pixels() {
        let fw = 4_u32;
        let fh = 4_u32;
        let mut frame = vec![0_u8; (fw * fh * 3) as usize];
        // Mark pixel (x=2, y=1) with (10, 20, 30)
        let idx = ((fh as usize / 4) * fw as usize + 2) * 3;
        frame[idx..idx + 3].copy_from_slice(&[10, 20, 30]);

        let tile = TileRect {
            x: 2,
            y: 1,
            width: 2,
            height: 2,
        };
        let crop = crop_rgb_tile(&frame, fw, fh, tile);
        assert_eq!(crop.len(), 2 * 2 * 3);
        assert_eq!(&crop[0..3], &[10, 20, 30]);
    }

    #[test]
    fn decode_yolo26_end2end_projects_into_frame_space() {
        let tile = TileRect {
            x: 500,
            y: 200,
            width: 640,
            height: 640,
        };
        let flat = [
            10.0, 20.0, 110.0, 220.0, 0.9, 1.0, // valid
            10.0, 20.0, 50.0, 60.0, 0.2, 0.0, // low score
            10.0, 20.0, 50.0, 60.0, 0.8, -1.0, // invalid class
        ];
        let dets = decode_yolo26_end2end(&flat, 3, (640, 640), tile, 0.5);
        assert_eq!(dets.len(), 1);
        assert_eq!(dets[0].class_id, 1);
        assert!((dets[0].bbox.x1 - 510.0).abs() < 1e-4);
        assert!((dets[0].bbox.y1 - 220.0).abs() < 1e-4);
        assert!((dets[0].bbox.x2 - 610.0).abs() < 1e-4);
        assert!((dets[0].bbox.y2 - 420.0).abs() < 1e-4);
    }

    #[test]
    fn decode_yolo_standard_handles_channel_major_tensor() {
        let tile = TileRect {
            x: 100,
            y: 50,
            width: 640,
            height: 640,
        };
        // Shape [6, 2] (4 box + 2 classes, 2 anchors)
        let flat = [
            100.0, 300.0, // xc
            100.0, 200.0, // yc
            40.0, 60.0, // w
            40.0, 80.0, // h
            0.1, 0.85, // class 0
            0.9, 0.2, // class 1
        ];
        let dets = decode_yolo_standard(&flat, 2, 2, (640, 640), tile, 0.5);
        assert_eq!(dets.len(), 2);
        assert_eq!(dets[0].class_id, 1);
        assert!((dets[0].bbox.x1 - 180.0).abs() < 1e-4);
        assert_eq!(dets[1].class_id, 0);
        assert!((dets[1].bbox.y2 - 290.0).abs() < 1e-4);
    }

    #[test]
    fn nms_and_wbf_fuse_cross_tile_duplicates() {
        let d1 = Detection {
            bbox: BBox {
                x1: 100.0,
                y1: 100.0,
                x2: 200.0,
                y2: 200.0,
            },
            score: 0.9,
            class_id: 0,
        };
        let d2 = Detection {
            bbox: BBox {
                x1: 108.0,
                y1: 104.0,
                x2: 208.0,
                y2: 204.0,
            },
            score: 0.6,
            class_id: 0,
        };
        let d_other = Detection {
            bbox: BBox {
                x1: 100.0,
                y1: 100.0,
                x2: 200.0,
                y2: 200.0,
            },
            score: 0.7,
            class_id: 1,
        };

        let nms = class_aware_nms(&[d1, d2, d_other], 0.5);
        assert_eq!(nms.len(), 2);

        let wbf = weighted_boxes_fusion(&[d1, d2, d_other], 0.5, 0.25);
        assert_eq!(wbf.len(), 2);
        let fused_x1 = (100.0 * 0.9 + 108.0 * 0.6) / 1.5;
        assert!((wbf[0].bbox.x1 - fused_x1).abs() < 1e-3);
    }

    #[test]
    fn sahi_engine_runs_end_to_end_with_mock_backend() {
        let cfg = TileConfig {
            frame_width: 1280,
            frame_height: 720,
            tile_width: 640,
            tile_height: 640,
            overlap_ratio: 0.25,
        };
        let frame = vec![128_u8; (cfg.frame_width * cfg.frame_height * 3) as usize];
        let mut engine = SahiEngine::new(MockNpuBackend::new((640, 640)));
        let (fused, tile_count) = engine.run_frame(&frame, &cfg, true, 0.5);
        assert!(tile_count >= 4);
        assert!(!fused.is_empty());
    }

    #[test]
    fn resize_rgb_bilinear_preserves_solid_color() {
        let src = [42_u8, 128, 250].repeat(4 * 4);
        let dst = resize_rgb_bilinear(&src, 4, 4, 6, 6);
        assert_eq!(dst.len(), 6 * 6 * 3);
        assert_eq!(&dst[0..3], &[42, 128, 250]);
        assert_eq!(&dst[dst.len() - 3..], &[42, 128, 250]);
    }

    #[test]
    fn rgb_to_nchw_f32_splits_channels_and_normalizes() {
        let rgb = [255_u8, 0, 128, 0, 255, 0];
        let nchw = rgb_to_nchw_f32(&rgb, 2, 1);
        assert_eq!(nchw.len(), 6);
        assert!((nchw[0] - 1.0).abs() < 1e-5);
        assert!((nchw[1] - 0.0).abs() < 1e-5);
        assert!((nchw[2] - 0.0).abs() < 1e-5);
        assert!((nchw[3] - 1.0).abs() < 1e-5);
        assert!((nchw[4] - (128.0 / 255.0)).abs() < 1e-5);
        assert!((nchw[5] - 0.0).abs() < 1e-5);
    }

    #[test]
    fn schedule_batches_splits_and_tracks_tail_padding() {
        let cfg = TileConfig {
            frame_width: 1280,
            frame_height: 720,
            tile_width: 640,
            tile_height: 640,
            overlap_ratio: 0.25,
        };
        let tiles = plan_tiles(&cfg);
        let batches = schedule_batches(&tiles, 4);
        assert!(!batches.is_empty());
        assert_eq!(
            batches.iter().map(|b| b.tiles.len()).sum::<usize>(),
            tiles.len()
        );
        for b in &batches[..batches.len() - 1] {
            assert_eq!(b.padded_count, 0);
        }
        let expected_pad = (4 - (tiles.len() % 4)) % 4;
        assert_eq!(batches[batches.len() - 1].padded_count, expected_pad);
    }

    #[test]
    fn schedule_batches_handles_zero_batch_safely() {
        let tile = TileRect {
            x: 0,
            y: 0,
            width: 640,
            height: 640,
        };
        assert!(schedule_batches(&[tile], 0).is_empty());
        assert!(schedule_batches(&[], 4).is_empty());
    }

    #[test]
    fn evaluate_detections_scores_exact_and_missed_boxes() {
        let gt1 = Detection {
            bbox: BBox {
                x1: 0.0,
                y1: 0.0,
                x2: 100.0,
                y2: 100.0,
            },
            score: 1.0,
            class_id: 0,
        };
        let gt2 = Detection {
            bbox: BBox {
                x1: 200.0,
                y1: 200.0,
                x2: 300.0,
                y2: 300.0,
            },
            score: 1.0,
            class_id: 0,
        };
        let pred_tp = Detection {
            bbox: BBox {
                x1: 2.0,
                y1: 2.0,
                x2: 102.0,
                y2: 102.0,
            },
            score: 0.9,
            class_id: 0,
        };
        let pred_fp = Detection {
            bbox: BBox {
                x1: 500.0,
                y1: 500.0,
                x2: 600.0,
                y2: 600.0,
            },
            score: 0.6,
            class_id: 0,
        };
        let summary = evaluate_detections(&[pred_tp, pred_fp], &[gt1, gt2], 0.5);
        assert_eq!(summary.true_positives, 1);
        assert_eq!(summary.false_positives, 1);
        assert_eq!(summary.false_negatives, 1);
        assert!((summary.precision - 0.5).abs() < 1e-5);
        assert!((summary.recall - 0.5).abs() < 1e-5);
        assert!((summary.f1 - 0.5).abs() < 1e-5);
    }

    #[test]
    fn evaluate_detections_enforces_class_match() {
        let gt = Detection {
            bbox: BBox {
                x1: 0.0,
                y1: 0.0,
                x2: 100.0,
                y2: 100.0,
            },
            score: 1.0,
            class_id: 1,
        };
        let pred_wrong_cls = Detection {
            bbox: BBox {
                x1: 0.0,
                y1: 0.0,
                x2: 100.0,
                y2: 100.0,
            },
            score: 0.95,
            class_id: 0,
        };
        let summary = evaluate_detections(&[pred_wrong_cls], &[gt], 0.5);
        assert_eq!(summary.true_positives, 0);
        assert_eq!(summary.false_positives, 1);
        assert_eq!(summary.false_negatives, 1);
    }

    #[test]
    fn decoders_reject_non_finite_boxes_and_zero_tiles() {
        let valid_tile = TileRect {
            x: 0,
            y: 0,
            width: 640,
            height: 640,
        };
        let scaled_tile = TileRect {
            x: 0,
            y: 0,
            width: 1280,
            height: 1280,
        };
        let zero_tile = TileRect {
            x: 0,
            y: 0,
            width: 0,
            height: 640,
        };

        let valid_e2e = [10.0, 20.0, 110.0, 220.0, 0.95, 0.0];
        assert_eq!(
            decode_yolo26_end2end(&valid_e2e, 1, (640, 640), valid_tile, 0.5).len(),
            1
        );
        assert!(decode_yolo26_end2end(&valid_e2e, 1, (640, 640), zero_tile, 0.5).is_empty());
        assert!(decode_yolo26_end2end(&valid_e2e, 1, (640, 640), valid_tile, f32::NAN).is_empty());

        let overflow_e2e = [0.0, 0.0, f32::MAX, 100.0, 0.95, 0.0];
        assert!(decode_yolo26_end2end(&overflow_e2e, 1, (640, 640), scaled_tile, 0.5).is_empty());

        let bad_e2e = [
            0.0,
            0.0,
            f32::INFINITY,
            100.0,
            0.95,
            0.0,
            f32::NAN,
            10.0,
            50.0,
            50.0,
            0.95,
            0.0,
        ];
        assert!(decode_yolo26_end2end(&bad_e2e, 2, (640, 640), valid_tile, 0.5).is_empty());

        // [5, 1] channel-major valid tensor
        let valid_std = [100.0, 100.0, 20.0, 20.0, 0.95];
        assert_eq!(
            decode_yolo_standard(&valid_std, 1, 1, (640, 640), valid_tile, 0.5).len(),
            1
        );
        assert!(decode_yolo_standard(&valid_std, 1, 1, (640, 640), zero_tile, 0.5).is_empty());
        assert!(
            decode_yolo_standard(&valid_std, 1, 1, (640, 640), valid_tile, f32::NAN).is_empty()
        );

        let overflow_std = [100.0, 100.0, f32::MAX, 20.0, 0.95];
        assert!(decode_yolo_standard(&overflow_std, 1, 1, (640, 640), scaled_tile, 0.5).is_empty());

        let bad_std = [100.0, 100.0, f32::INFINITY, 20.0, 0.95];
        assert!(decode_yolo_standard(&bad_std, 1, 1, (640, 640), valid_tile, 0.5).is_empty());
    }

    #[test]
    fn wbf_and_nms_handle_zero_weights_and_non_finite_inputs() {
        let a = Detection {
            bbox: BBox {
                x1: 10.0,
                y1: 20.0,
                x2: 50.0,
                y2: 60.0,
            },
            score: 0.0,
            class_id: 0,
        };
        let b = Detection {
            bbox: BBox {
                x1: 12.0,
                y1: 22.0,
                x2: 52.0,
                y2: 62.0,
            },
            score: 0.0,
            class_id: 0,
        };
        let bad_box = Detection {
            bbox: BBox {
                x1: 0.0,
                y1: 0.0,
                x2: f32::INFINITY,
                y2: 50.0,
            },
            score: 0.99,
            class_id: 0,
        };
        let bad_score = Detection {
            bbox: BBox {
                x1: 10.0,
                y1: 20.0,
                x2: 50.0,
                y2: 60.0,
            },
            score: f32::NAN,
            class_id: 0,
        };

        let fused = weighted_boxes_fusion(&[a, b, bad_box, bad_score], 0.5, 0.0);
        assert_eq!(fused.len(), 1);
        assert!((fused[0].bbox.x1 - 11.0).abs() < 1e-4);
        assert!((fused[0].bbox.y1 - 21.0).abs() < 1e-4);
        assert!((fused[0].bbox.x2 - 51.0).abs() < 1e-4);
        assert!((fused[0].bbox.y2 - 61.0).abs() < 1e-4);

        // Non-finite iou_threshold / skip_box_threshold fall back cleanly.
        let fused_nan = weighted_boxes_fusion(&[a, b], f32::NAN, f32::NAN);
        assert_eq!(fused_nan.len(), 1);

        let nms = class_aware_nms(&[a, b, bad_box, bad_score], f32::NAN);
        assert_eq!(nms.len(), 1);
        assert!(nms[0].bbox.is_finite());
    }

    #[test]
    fn crop_rgb_tile_into_reuses_scratch_buffer() {
        // 4x4 RGB frame where each pixel (x, y) has RGB = (x, y, x + y).
        let mut frame = Vec::with_capacity(4 * 4 * 3);
        for y in 0_u8..4 {
            for x in 0_u8..4 {
                frame.extend_from_slice(&[x, y, x + y]);
            }
        }
        let mut scratch = Vec::with_capacity(64);
        let initial_cap = scratch.capacity();
        assert!(crop_rgb_tile_into(
            &frame,
            4,
            4,
            TileRect {
                x: 1,
                y: 2,
                width: 2,
                height: 2,
            },
            &mut scratch
        ));
        assert_eq!(
            scratch,
            vec![
                1, 2, 3, 2, 2, 4, // row y=2, x=1..2
                1, 3, 4, 2, 3, 5, // row y=3, x=1..2
            ]
        );
        assert_eq!(scratch.capacity(), initial_cap);
        assert!(!crop_rgb_tile_into(
            &frame,
            4,
            4,
            TileRect {
                x: 3,
                y: 0,
                width: 2,
                height: 2,
            },
            &mut scratch
        ));
        assert!(scratch.is_empty());
    }

    #[test]
    fn sahi_engine_run_frame_with_global_records_global_and_short_frames() {
        struct RecordingBackend {
            calls: Vec<(TileRect, Vec<u8>)>,
        }

        impl NpuBackend for RecordingBackend {
            fn name(&self) -> &'static str {
                "recording"
            }

            fn input_size(&self) -> (u32, u32) {
                (4, 4)
            }

            fn infer_tile(&mut self, tile_rgb: &[u8], tile: TileRect) -> Vec<Detection> {
                self.calls.push((tile, tile_rgb.to_vec()));
                vec![Detection {
                    bbox: BBox {
                        x1: tile.x as f32,
                        y1: tile.y as f32,
                        x2: (tile.x + tile.width) as f32,
                        y2: (tile.y + tile.height) as f32,
                    },
                    score: 0.9,
                    class_id: 0,
                }]
            }
        }

        let cfg = TileConfig {
            frame_width: 8,
            frame_height: 6,
            tile_width: 4,
            tile_height: 4,
            overlap_ratio: 0.0,
        };
        let frame = [42_u8, 84, 126].repeat(8 * 6);
        let mut engine = SahiEngine::new(RecordingBackend { calls: Vec::new() });
        let (fused, total_passes) = engine.run_frame_with_global(&frame, &cfg, true, 0.5);
        assert_eq!(total_passes, 5); // 1 global pass + 4 (2x2) tile passes
        assert_eq!(engine.backend.calls.len(), 5);
        assert_eq!(
            engine.backend.calls[0].0,
            TileRect {
                x: 0,
                y: 0,
                width: 8,
                height: 6,
            }
        );
        assert_eq!(engine.backend.calls[0].1, [42_u8, 84, 126].repeat(4 * 4));
        assert!(!fused.is_empty());

        // Short frame buffer must report 0 passes instead of planned tile count.
        let mut short_engine = SahiEngine::new(RecordingBackend { calls: Vec::new() });
        let (short_det, short_passes) = short_engine.run_frame(&[1_u8; 10], &cfg, true, 0.5);
        assert!(short_det.is_empty());
        assert_eq!(short_passes, 0);
        assert!(short_engine.backend.calls.is_empty());
    }

    #[test]
    fn sahi_engine_resizes_mismatched_tiles_to_backend_input_size() {
        struct FixedSizeCheckBackend {
            expected: (u32, u32),
            seen_lens: Vec<usize>,
        }

        impl NpuBackend for FixedSizeCheckBackend {
            fn name(&self) -> &'static str {
                "size-check"
            }

            fn input_size(&self) -> (u32, u32) {
                self.expected
            }

            fn infer_tile(&mut self, tile_rgb: &[u8], _tile: TileRect) -> Vec<Detection> {
                self.seen_lens.push(tile_rgb.len());
                Vec::new()
            }
        }

        let cfg = TileConfig {
            frame_width: 12,
            frame_height: 10,
            tile_width: 8,
            tile_height: 8,
            overlap_ratio: 0.0,
        };
        let frame = [50_u8, 100, 150].repeat(12 * 10);
        let mut engine = SahiEngine::new(FixedSizeCheckBackend {
            expected: (4, 4),
            seen_lens: Vec::new(),
        });
        let (_fused, passes) = engine.run_frame(&frame, &cfg, true, 0.5);
        assert!(passes > 0);
        assert!(engine.backend.seen_lens.iter().all(|&l| l == 4 * 4 * 3));
    }

    #[test]
    fn preprocess_into_reuses_capacity_and_rejects_invalid_dims() {
        let src = [10_u8, 20, 30].repeat(4 * 4);
        let mut buf = Vec::with_capacity(64 * 3);
        let cap = buf.capacity();
        assert!(resize_rgb_bilinear_into(&src, 4, 4, 6, 6, &mut buf));
        assert_eq!(buf.len(), 6 * 6 * 3);
        assert_eq!(buf.capacity(), cap);
        assert!(!resize_rgb_bilinear_into(&src, 0, 4, 6, 6, &mut buf));
        assert!(buf.is_empty());

        let mut nchw = Vec::with_capacity(128);
        let nchw_cap = nchw.capacity();
        assert!(rgb_to_nchw_f32_into(&src, 4, 4, &mut nchw));
        assert_eq!(nchw.len(), 4 * 4 * 3);
        assert_eq!(nchw.capacity(), nchw_cap);
        assert!(!rgb_to_nchw_f32_into(&[0_u8; 3], 4, 4, &mut nchw));
        assert!(nchw.is_empty());
    }

    #[test]
    fn altitude_adaptive_tile_always_aligns_with_unaligned_bounds() {
        let low = altitude_adaptive_tile_size(10.0, 640, 330, 950);
        let high = altitude_adaptive_tile_size(120.0, 640, 330, 950);
        assert_eq!(low % 32, 0);
        assert_eq!(high % 32, 0);
        assert!(high >= 330 && low <= 950);
    }

    #[test]
    fn wbf_and_nms_do_not_merge_disjoint_boxes_at_zero_iou_threshold() {
        let a = Detection {
            bbox: BBox {
                x1: 0.0,
                y1: 0.0,
                x2: 10.0,
                y2: 10.0,
            },
            score: 0.9,
            class_id: 0,
        };
        let b = Detection {
            bbox: BBox {
                x1: 100.0,
                y1: 100.0,
                x2: 110.0,
                y2: 110.0,
            },
            score: 0.8,
            class_id: 0,
        };
        assert_eq!(weighted_boxes_fusion(&[a, b], 0.0, 0.0).len(), 2);
        assert_eq!(class_aware_nms(&[a, b], 0.0).len(), 2);
    }

    #[test]
    fn average_precision_and_evaluate_handle_non_finite_and_ranking() {
        let gt1 = Detection {
            bbox: BBox {
                x1: 0.0,
                y1: 0.0,
                x2: 10.0,
                y2: 10.0,
            },
            score: 1.0,
            class_id: 0,
        };
        let gt2 = Detection {
            bbox: BBox {
                x1: 20.0,
                y1: 20.0,
                x2: 30.0,
                y2: 30.0,
            },
            score: 1.0,
            class_id: 0,
        };
        let tp1 = Detection {
            bbox: gt1.bbox,
            score: 0.9,
            class_id: 0,
        };
        let fp = Detection {
            bbox: BBox {
                x1: 50.0,
                y1: 50.0,
                x2: 60.0,
                y2: 60.0,
            },
            score: 0.7,
            class_id: 0,
        };
        let tp2 = Detection {
            bbox: gt2.bbox,
            score: 0.5,
            class_id: 0,
        };
        let bad = Detection {
            bbox: BBox {
                x1: f32::NAN,
                y1: 0.0,
                x2: 10.0,
                y2: 10.0,
            },
            score: 0.99,
            class_id: 0,
        };
        // Ranked order: TP(p=1.0, r=0.5), FP(p=0.5, r=0.5), TP(p=2/3, r=1.0)
        // AP = 0.5 * 1.0 + 0.5 * (2/3) = 5/6
        let ap = average_precision(&[tp1, fp, tp2, bad], &[gt1, gt2, bad], 0, 0.5);
        assert!((ap - (5.0 / 6.0)).abs() < 1e-4);

        let summary = evaluate_detections(&[tp1, bad], &[gt1, bad], f32::NAN);
        assert_eq!(summary.true_positives, 1);
        assert_eq!(summary.false_positives, 0);
        assert_eq!(summary.false_negatives, 0);
    }
}
