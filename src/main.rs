//! Command-line 4K tiling and Weighted Boxes Fusion benchmark for `edge-sahi-rs`.

use std::time::Instant;

use edge_sahi_rs::{MockNpuBackend, SahiEngine, TileConfig};

fn main() {
    let cfg = TileConfig {
        frame_width: 3840,
        frame_height: 2160,
        tile_width: 640,
        tile_height: 640,
        overlap_ratio: 0.2,
    };
    let frame = vec![127_u8; (cfg.frame_width * cfg.frame_height * 3) as usize];
    let mut engine = SahiEngine::new(MockNpuBackend::new((640, 640)));

    let start = Instant::now();
    let (detections, tile_count) = engine.run_frame(&frame, &cfg, true, 0.5);
    let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;

    println!(
        "edge-sahi-rs | 4K ({}x{}) | {} tiles (640x640, overlap 0.20) | {} WBF detections | {:.2} ms (tile+mock+fuse)",
        cfg.frame_width,
        cfg.frame_height,
        tile_count,
        detections.len(),
        elapsed_ms
    );
}
