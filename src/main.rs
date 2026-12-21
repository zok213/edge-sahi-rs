//! Configurable CLI benchmark for `edge-sahi-rs` (4K tiling, altitude scaling, WBF/NMS, JSON).

use std::env;
use std::time::Instant;

use edge_sahi_rs::{MockNpuBackend, SahiEngine, TileConfig, altitude_adaptive_tile_size};

struct CliArgs {
    frame_w: u32,
    frame_h: u32,
    tile: u32,
    overlap: f32,
    altitude: Option<f32>,
    use_wbf: bool,
    json: bool,
}

impl Default for CliArgs {
    fn default() -> Self {
        Self {
            frame_w: 3840,
            frame_h: 2160,
            tile: 640,
            overlap: 0.2,
            altitude: None,
            use_wbf: true,
            json: false,
        }
    }
}

fn parse_args() -> CliArgs {
    let mut cfg = CliArgs::default();
    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--frame" => {
                if let Some(val) = args.next()
                    && let Some((w, h)) = val.split_once('x')
                    && let (Ok(pw), Ok(ph)) = (w.parse::<u32>(), h.parse::<u32>())
                {
                    cfg.frame_w = pw;
                    cfg.frame_h = ph;
                }
            }
            "--tile" => {
                if let Some(val) = args.next()
                    && let Ok(t) = val.parse::<u32>()
                {
                    cfg.tile = t;
                }
            }
            "--overlap" => {
                if let Some(val) = args.next()
                    && let Ok(o) = val.parse::<f32>()
                {
                    cfg.overlap = o;
                }
            }
            "--altitude" => {
                if let Some(val) = args.next()
                    && let Ok(a) = val.parse::<f32>()
                {
                    cfg.altitude = Some(a);
                }
            }
            "--nms" => cfg.use_wbf = false,
            "--json" => cfg.json = true,
            "--bench" => {}
            _ => {}
        }
    }
    cfg
}

fn main() {
    let cli = parse_args();
    let tile_size = match cli.altitude {
        Some(alt) => altitude_adaptive_tile_size(alt, cli.tile, 320, 960),
        None => cli.tile,
    };

    let cfg = TileConfig {
        frame_width: cli.frame_w,
        frame_height: cli.frame_h,
        tile_width: tile_size,
        tile_height: tile_size,
        overlap_ratio: cli.overlap,
    };
    let frame = vec![127_u8; (cfg.frame_width as usize) * (cfg.frame_height as usize) * 3];
    let mut engine = SahiEngine::new(MockNpuBackend::new((tile_size, tile_size)));

    let start = Instant::now();
    let (detections, tile_count) = engine.run_frame(&frame, &cfg, cli.use_wbf, 0.5);
    let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
    let mode = if cli.use_wbf { "wbf" } else { "nms" };

    if cli.json {
        println!(
            "{{\"frame\":\"{}x{}\",\"tile\":{},\"overlap\":{:.2},\"tiles\":{},\"mode\":\"{}\",\"detections\":{},\"elapsed_ms\":{:.2}}}",
            cfg.frame_width,
            cfg.frame_height,
            tile_size,
            cfg.overlap_ratio,
            tile_count,
            mode,
            detections.len(),
            elapsed_ms
        );
    } else {
        println!(
            "edge-sahi-rs | {}x{} | {} tiles ({}x{}, overlap {:.2}) | {} {} detections | {:.2} ms (tile+mock+fuse)",
            cfg.frame_width,
            cfg.frame_height,
            tile_count,
            tile_size,
            tile_size,
            cfg.overlap_ratio,
            detections.len(),
            mode.to_uppercase(),
            elapsed_ms
        );
    }
}
