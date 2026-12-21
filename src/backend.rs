//! Pluggable fixed-tensor NPU backend trait and full-frame SAHI execution engine.

use crate::decode::{BBox, Detection};
use crate::fusion::{class_aware_nms, weighted_boxes_fusion};
use crate::tiler::{TileConfig, TileRect, crop_rgb_tile, plan_tiles};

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
        let tiles = plan_tiles(cfg);
        let tile_count = tiles.len();
        let mut all_detections = Vec::new();

        for tile in tiles {
            let crop = crop_rgb_tile(frame_rgb, cfg.frame_width, cfg.frame_height, tile);
            if !crop.is_empty() {
                all_detections.extend(self.backend.infer_tile(&crop, tile));
            }
        }

        let fused = if use_wbf {
            weighted_boxes_fusion(&all_detections, iou_threshold, 0.25)
        } else {
            class_aware_nms(&all_detections, iou_threshold)
        };
        (fused, tile_count)
    }
}
