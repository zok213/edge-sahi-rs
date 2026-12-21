//! Demonstrates altitude-adaptive tile sizing and batch scheduling across UAV flight heights.

use edge_sahi_rs::{TileConfig, altitude_adaptive_tile_size, plan_tiles, schedule_batches};

fn main() {
    let altitudes = [20.0_f32, 30.0, 45.0, 60.0, 90.0, 120.0];
    let frame_w = 3840_u32;
    let frame_h = 2160_u32;
    let batch_size = 4_usize;

    println!("Altitude (m) | Tile (px) | Total Tiles | Batches (bs={batch_size}) | Tail Pad");
    println!("-------------|-----------|-------------|----------------|---------");
    for alt in altitudes {
        let tile = altitude_adaptive_tile_size(alt, 640, 320, 960);
        let cfg = TileConfig {
            frame_width: frame_w,
            frame_height: frame_h,
            tile_width: tile,
            tile_height: tile,
            overlap_ratio: 0.2,
        };
        let tiles = plan_tiles(&cfg);
        let batches = schedule_batches(&tiles, batch_size);
        let tail_pad = batches.last().map_or(0, |b| b.padded_count);
        println!(
            "{alt:>12.0} | {tile:>9} | {:>11} | {:>14} | {tail_pad:>8}",
            tiles.len(),
            batches.len()
        );
    }
}
