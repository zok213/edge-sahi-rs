# Architecture — `edge-sahi-rs`

Zero-dependency, `#![forbid(unsafe_code)]` modular pipeline designed for fixed-shape Edge NPU inference (`Hailo-8/8L`, `Qualcomm QNN`, `Rockchip RKNN`, `NVIDIA Jetson`).

```text
Full Frame (H×W×3 RGB u8)
   │
   ▼
tiler::altitude_adaptive_tile_size / plan_tiles / crop_rgb_tile
   │
   ▼
preprocess::resize_rgb_bilinear / rgb_to_nchw_f32
   │
   ▼
batch::schedule_batches (fixed batch slots + tail padding count)
   │
   ▼
backend::NpuBackend (pluggable HailoRT / QNN / RKNN / TensorRT)
   │
   ▼
decode::decode_yolo26_end2end [N,6] | decode_yolo_standard [4+C,A]
   │
   ▼
fusion::weighted_boxes_fusion (WBF) | class_aware_nms
   │
   ▼
metrics::evaluate_detections (TP / FP / FN / Precision / Recall / F1)
```

## Module Responsibilities
| Module | Responsibility |
| :--- | :--- |
| `src/tiler.rs` | Edge-clamped overlapping tile planner, 32-px aligned altitude scaling, RGB row-slice cropper |
| `src/preprocess.rs` | Safe bilinear RGB resize and planar NCHW `[0.0, 1.0]` `f32` normalization |
| `src/batch.rs` | Fixed-size batch scheduler tracking tail padding slots for compiled NPU graphs |
| `src/backend.rs` | Hardware-agnostic `NpuBackend` trait, `MockNpuBackend`, and `SahiEngine` orchestrator |
| `src/decode.rs` | Flat-tensor decoders for YOLO26 end-to-end (`[N, 6]`) and YOLOv8/11/12 (`[4+C, A]`) with full-frame projection |
| `src/fusion.rs` | Class-aware greedy NMS and confidence-weighted boxes fusion (WBF) |
| `src/metrics.rs` | Greedy IoU matching and Precision/Recall/F1 evaluation |

## Integrating a Real NPU Runtime
Implement `NpuBackend` in a separate adapter crate (keeping the core crate zero-dependency):
- **Hailo-8 / 8L:** wrap `hailort-sys` / `libhailort` virtual streams inside `infer_tile`.
- **Qualcomm QNN / Rockchip RKNN / TensorRT:** pass `rgb_to_nchw_f32(...)` into `ort` v2 with the target Execution Provider enabled.
