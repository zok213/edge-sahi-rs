//! Pluggable fixed-tensor NPU backend trait and full-frame SAHI execution engine.

use crate::decode::{BBox, Detection};
use crate::fusion::{class_aware_nms, weighted_boxes_fusion};
use crate::preprocess::resize_rgb_bilinear_into;
use crate::tiler::{TileConfig, TileRect, crop_rgb_tile_into, plan_tiles};

/// Hardware-agnostic interface implemented by Edge NPU runtimes such as HailoRT (`hailort-sys`),
/// Qualcomm QNN (`ort` QNN EP), Rockchip RKNN (`rknpu2-rs`), or NVIDIA TensorRT.
pub trait NpuBackend {
    /// Human-readable backend identifier.
    fn name(&self) -> &'static str;

    /// Fixed `(width, height)` input tensor expected by the compiled NPU model.
    fn input_size(&self) -> (u32, u32);

    /// Executes inference on a packed RGB tile and returns detections in full-frame coordinates.
    fn infer_tile(&mut self, tile_rgb: &[u8], tile: TileRect) -> Vec<Detection>;
}

/// Deterministic mock NPU backend used for unit tests and host-side tiling/fusion benchmarks.
#[derive(Debug, Clone)]
pub struct MockNpuBackend {
    input_size: (u32, u32),
    stride: usize,
}

impl MockNpuBackend {
    /// Creates a new mock backend expecting `input_size` tiles.
    #[must_use]
    pub const fn new(input_size: (u32, u32)) -> Self {
        Self {
            input_size,
            stride: 0,
        }
    }
}

impl NpuBackend for MockNpuBackend {
    fn name(&self) -> &'static str {
        "mock-npu"
    }

    fn input_size(&self) -> (u32, u32) {
        self.input_size
    }

    fn infer_tile(&mut self, tile_rgb: &[u8], tile: TileRect) -> Vec<Detection> {
        let idx = self.stride;
        self.stride = self.stride.saturating_add(1);
        if tile_rgb.is_empty() {
            return Vec::new();
        }
        let cx = tile.x as f32 + tile.width as f32 * 0.5;
        let cy = tile.y as f32 + tile.height as f32 * 0.5;
        let score = 0.72 + ((idx % 5) as f32) * 0.05;
        vec![Detection {
            bbox: BBox {
                x1: cx - 24.0,
                y1: cy - 24.0,
                x2: cx + 24.0,
                y2: cy + 24.0,
            },
            score: score.min(0.99),
            class_id: idx % 2,
        }]
    }
}

/// End-to-end SAHI engine that slices frames, runs a pluggable [`NpuBackend`], and fuses outputs.
#[derive(Debug)]
pub struct SahiEngine<B: NpuBackend> {
    /// Underlying hardware or mock backend.
    pub backend: B,
}

impl<B: NpuBackend> SahiEngine<B> {
    /// Wraps a backend instance in a [`SahiEngine`].
    #[must_use]
    pub const fn new(backend: B) -> Self {
        Self { backend }
    }

    /// Runs tiled inference over `frame_rgb` (`H x W x 3`) and fuses cross-tile detections.
    pub fn run_frame(
        &mut self,
        frame_rgb: &[u8],
        cfg: &TileConfig,
        use_wbf: bool,
        iou_threshold: f32,
    ) -> (Vec<Detection>, usize) {
        self.run_frame_internal(frame_rgb, cfg, use_wbf, iou_threshold, false)
    }

    /// Runs a downsampled full-frame pass plus tiled inference over `frame_rgb` (`H x W x 3`)
    /// and fuses multi-scale detections together.
    pub fn run_frame_with_global(
        &mut self,
        frame_rgb: &[u8],
        cfg: &TileConfig,
        use_wbf: bool,
        iou_threshold: f32,
    ) -> (Vec<Detection>, usize) {
        self.run_frame_internal(frame_rgb, cfg, use_wbf, iou_threshold, true)
    }

    fn run_frame_internal(
        &mut self,
        frame_rgb: &[u8],
        cfg: &TileConfig,
        use_wbf: bool,
        iou_threshold: f32,
        include_global: bool,
    ) -> (Vec<Detection>, usize) {
        let (in_w, in_h) = self.backend.input_size();
        if in_w == 0 || in_h == 0 {
            return (Vec::new(), 0);
        }

        let tiles = plan_tiles(cfg);
        let mut inference_passes = 0_usize;
        let mut all_detections = Vec::new();
        let mut crop_scratch = Vec::new();
        let mut resize_scratch = Vec::new();

        if include_global && !tiles.is_empty() {
            let resized = resize_rgb_bilinear_into(
                frame_rgb,
                cfg.frame_width,
                cfg.frame_height,
                in_w,
                in_h,
                &mut resize_scratch,
            );
            if resized {
                let full_tile = TileRect {
                    x: 0,
                    y: 0,
                    width: cfg.frame_width,
                    height: cfg.frame_height,
                };
                all_detections.extend(self.backend.infer_tile(&resize_scratch, full_tile));
                inference_passes = inference_passes.saturating_add(1);
            }
        }

        for tile in tiles {
            if !crop_rgb_tile_into(
                frame_rgb,
                cfg.frame_width,
                cfg.frame_height,
                tile,
                &mut crop_scratch,
            ) {
                continue;
            }
            if tile.width == in_w && tile.height == in_h {
                all_detections.extend(self.backend.infer_tile(&crop_scratch, tile));
                inference_passes = inference_passes.saturating_add(1);
            } else if resize_rgb_bilinear_into(
                &crop_scratch,
                tile.width,
                tile.height,
                in_w,
                in_h,
                &mut resize_scratch,
            ) {
                all_detections.extend(self.backend.infer_tile(&resize_scratch, tile));
                inference_passes = inference_passes.saturating_add(1);
            }
        }

        let fused = if use_wbf {
            weighted_boxes_fusion(&all_detections, iou_threshold, 0.25)
        } else {
            class_aware_nms(&all_detections, iou_threshold)
        };
        (fused, inference_passes)
    }
}
