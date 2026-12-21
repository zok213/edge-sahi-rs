# edge-sahi-rs

[![CI](https://github.com/zok213/edge-sahi-rs/actions/workflows/ci.yml/badge.svg)](https://github.com/zok213/edge-sahi-rs/actions/workflows/ci.yml)
![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)

Zero-dependency, `#![forbid(unsafe_code)]` **Rust** implementation of **Slicing-Aided Hyper Inference (SAHI)**, altitude-adaptive tiling, preprocessing, batch scheduling, YOLO26/YOLOv8 decoding, **Weighted Boxes Fusion (WBF)**, and evaluation metrics for fixed-tensor Edge NPUs (`Hailo-8/8L`, `Qualcomm QNN`, `Rockchip RKNN`, and `NVIDIA Jetson`).

## Why?
Python SAHI adds heavy CPU/GIL overhead and NumPy copies on high-resolution `4K` UAV and CCTV streams feeding fixed-shape NPU tensors (e.g., `640×640`). `edge-sahi-rs` keeps tiling, preprocessing, scheduling, projection, fusion, and evaluation strictly in zero-dependency safe Rust behind a tiny `NpuBackend` trait. See [`ARCHITECTURE.md`](ARCHITECTURE.md) for module boundaries.

## Modules
- **`tiler`** — edge-clamped tile grid, 32-px aligned altitude-adaptive sizing, RGB row-slice cropping
- **`preprocess`** — bilinear RGB resize & planar NCHW `[0.0, 1.0]` `f32` normalization
- **`batch`** — fixed-size batch scheduler with tail-padding tracking for compiled NPU engines
- **`decode`** — YOLO26 `[N, 6]` end-to-end (NMS-free) & YOLOv8/11/12 `[4+C, A]` decoders
- **`fusion`** — cross-tile **WBF** & class-aware **NMS**
- **`metrics`** — IoU matching with Precision / Recall / F1 summary
- **`backend`** — `NpuBackend` trait, `MockNpuBackend`, and `SahiEngine`

## Linux CI Benchmark (`Release`, `ubuntu-latest`)
```text
edge-sahi-rs | 4K (3840x2160) | 32 tiles (640x640, overlap 0.20) | 32 WBF detections | 4.50 ms (tile+mock+fuse)
```

## CLI & Examples
```bash
cargo test
cargo run --release -- --frame 3840x2160 --tile 640 --overlap 0.2
cargo run --release -- --frame 3840x2160 --altitude 90 --nms --json
cargo run --release --example uav_altitude_sweep
```

## Roadmap
- Optional `hailort` adapter wrapping `hailort-sys` / `libhailort` (`Hailo-8` / `8L`).
- Optional `ort` feature flag supporting Qualcomm `QNN`, Rockchip `RKNN`, and `TensorRT` execution providers.
- Optional `PyO3` bindings for drop-in use inside existing Python CV pipelines.
