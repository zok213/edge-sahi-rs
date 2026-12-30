# edge-sahi-rs

[![CI](https://github.com/zok213/edge-sahi-rs/actions/workflows/ci.yml/badge.svg)](https://github.com/zok213/edge-sahi-rs/actions/workflows/ci.yml)
[![crates.io](https://img.shields.io/crates/v/edge-sahi-rs.svg)](https://crates.io/crates/edge-sahi-rs)
[![docs.rs](https://docs.rs/edge-sahi-rs/badge.svg)](https://docs.rs/edge-sahi-rs)
![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)

Zero-dependency, `#![forbid(unsafe_code)]` **Rust** implementation of **Slicing-Aided Hyper Inference (SAHI)**, altitude-adaptive tiling, preprocessing, batch scheduling, YOLO26/YOLOv8 decoding, **Weighted Boxes Fusion (WBF)**, and evaluation metrics for fixed-tensor Edge NPUs (`Hailo-8/8L`, `Qualcomm QNN`, `Rockchip RKNN`, and `NVIDIA Jetson`).

## Benchmarks (`Release`, tile + mock NPU + fuse)
Measured with `1` warmup + `9` timed runs per config on Windows `x86_64` (plus `ubuntu-latest` CI `4K` reference):

| Frame | Config | Tiles | Fusion | Median | Min |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `1920×1080` | `640×640`, overlap `0.20` | `8` | `WBF` (`8` dets) | **`1.48 ms`** | `0.84 ms` |
| `2560×1440` | `640×640`, overlap `0.20` | `15` | `WBF` (`15` dets) | **`2.19 ms`** | `1.59 ms` |
| `3840×2160` (4K) | `640×640`, overlap `0.20` | `32` | `WBF` (`32` dets) | **`5.13 ms`** | `4.03 ms` |
| `3840×2160` (4K UAV `90m`) | `320×320`, overlap `0.20` | `135` | `NMS` (`135` dets) | **`3.48 ms`** | `2.69 ms` |
| `3840×2160` (`ubuntu-latest` CI) | `640×640`, overlap `0.20` | `32` | `WBF` (`32` dets) | **`4.50 ms`** | — |

## Quickstart
```bash
cargo add edge-sahi-rs
cargo run --release -- --frame 3840x2160 --tile 640 --overlap 0.2
```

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
