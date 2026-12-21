# edge-sahi-rs

[![CI](https://github.com/zok213/edge-sahi-rs/actions/workflows/ci.yml/badge.svg)](https://github.com/zok213/edge-sahi-rs/actions/workflows/ci.yml)
![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)

Zero-dependency, `#![forbid(unsafe_code)]` **Rust** implementation of **Slicing-Aided Hyper Inference (SAHI)**, altitude-adaptive tiling, YOLO26/YOLOv8 flat-tensor decoding, and **Weighted Boxes Fusion (WBF)** for fixed-tensor Edge NPUs (`Hailo-8/8L`, `Qualcomm QNN`, `Rockchip RKNN`, and `NVIDIA Jetson`).

## Why?
Python SAHI adds heavy CPU/GIL overhead and NumPy copies on high-resolution `4K` UAV and CCTV streams feeding fixed-shape NPU tensors (e.g., `640×640`). `edge-sahi-rs` keeps the tiling, projection, and cross-tile fusion layer strictly in zero-dependency safe Rust behind a tiny `NpuBackend` trait.

## Pipeline
```text
4K RGB Frame
   │
   ▼
Altitude-Adaptive Tiler (32px NPU-aligned, clamped edge coverage)
   │
   ▼
Pluggable NpuBackend trait (HailoRT / Qualcomm QNN / RKNN / TensorRT)
   │
   ▼
YOLO26 [N, 6] end-to-end (NMS-free) & YOLOv8/11/12 [4+C, A] Decoders
   │
   ▼
Cross-Tile Weighted Boxes Fusion (WBF) or Class-Aware NMS
```

## Quick Start
```rust
use edge_sahi_rs::{MockNpuBackend, SahiEngine, TileConfig};

let cfg = TileConfig {
    frame_width: 3840,
    frame_height: 2160,
    tile_width: 640,
    tile_height: 640,
    overlap_ratio: 0.2,
};
let frame_rgb = vec![0_u8; (cfg.frame_width * cfg.frame_height * 3) as usize];
let mut engine = SahiEngine::new(MockNpuBackend::new((640, 640)));
let (detections, tile_count) = engine.run_frame(&frame_rgb, &cfg, true, 0.5);
```

Run tests and the 4K tiling + fusion benchmark:
```bash
cargo test
cargo run --release -- --bench
```

## Roadmap
- Optional `hailort` adapter wrapping `hailort-sys` / `libhailort` (`Hailo-8` / `8L`).
- Optional `ort` feature flag supporting Qualcomm `QNN`, Rockchip `RKNN`, and `TensorRT` execution providers.
- Optional `PyO3` bindings for drop-in use inside existing Python CV pipelines.
