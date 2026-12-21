//! Fixed-size tile batch scheduler for compiled Edge NPU engines (e.g. Hailo-8, TensorRT).

use crate::tiler::TileRect;

/// A batch of tiles sized for a fixed-batch NPU execution slot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TileBatch {
    /// Actual image tiles assigned to this batch.
    pub tiles: Vec<TileRect>,
    /// Number of dummy padding slots needed to fill `max_batch_size`.
    pub padded_count: usize,
}

/// Groups `tiles` into sequential batches of at most `max_batch_size`, recording trailing padding.
///
/// Returns an empty vector if `tiles` is empty or `max_batch_size` is zero.
#[must_use]
pub fn schedule_batches(tiles: &[TileRect], max_batch_size: usize) -> Vec<TileBatch> {
    if tiles.is_empty() || max_batch_size == 0 {
        return Vec::new();
    }

    let mut batches = Vec::with_capacity(tiles.len().div_ceil(max_batch_size));
    for chunk in tiles.chunks(max_batch_size) {
        let padded_count = max_batch_size - chunk.len();
        batches.push(TileBatch {
            tiles: chunk.to_vec(),
            padded_count,
        });
    }
    batches
}
