//! SRAM/tile occupancy and batch planning for non-SIMT accelerators
//! (NPUs, TPUs, FPGAs, and dataflow ASICs).
//!
//! Parallel to [`crate::occupancy`] (which plans SIMT warp/block launches),
//! this module preserves missing readings (including `SramCapacityBytes::UNKNOWN`) instead of
//! fabricating bounds.

use crate::{SramCapacityBytes, TileBytes};
use core::num::NonZeroU32;

use themis::TpuTopology;

/// Planned tiled batch launch for a matrix or dataflow accelerator.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TileLaunchShape {
    /// Number of tiles required to cover the logical work items.
    pub batch_tiles: u32,
    /// Logical elements handled per tile.
    pub tile_elements: u32,
    /// Optional device-wide resident tile capacity hint.
    pub resident_tiles: Option<u32>,
}

/// Provider-supplied SRAM and tile capacities for occupancy planning.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TilePlanInput {
    /// Combined on-chip SRAM bytes required by one tile.
    pub sram_bytes_per_tile: TileBytes,
    /// Logical elements processed per tile.
    pub tile_elements: u32,
    /// Accelerator core/tile-engine count (`None` when unreported).
    pub compute_cores: Option<NonZeroU32>,
    /// On-chip SRAM bytes per core/unit ([`SramCapacityBytes::UNKNOWN`] when unreported).
    pub on_chip_sram_bytes: SramCapacityBytes,
    /// Maximum hardware concurrent-tile slots per core (`None` when unreported).
    pub max_resident_tiles_per_core: Option<NonZeroU32>,
}

/// Plan the number of tiles covering `work_items` elements.
///
/// Returns `None` when `tile_elements == 0`. Tile counts saturate at `u32::MAX`.
#[must_use]
pub const fn plan_tile_batch(tile_elements: u32, work_items: u64) -> Option<TileLaunchShape> {
    if tile_elements == 0 {
        return None;
    }
    let tiles = work_items.div_ceil(tile_elements as u64);
    Some(TileLaunchShape {
        batch_tiles: if tiles > u32::MAX as u64 {
            u32::MAX
        } else {
            tiles as u32
        },
        tile_elements,
        resident_tiles: None,
    })
}

/// Device-wide resident tile capacity derived from SRAM and slot limits.
///
/// Returns `None` when `compute_cores` is unreported or neither SRAM nor
/// concurrent-tile slots constrain residency.
///
/// # Examples
///
/// ```
/// use core::num::NonZeroU32;
/// use moirai_gpu::{SramCapacityBytes, TileBytes, TilePlanInput, sram_resident_tiles};
///
/// let input = TilePlanInput {
///     sram_bytes_per_tile: TileBytes::new(4096),
///     tile_elements: 128,
///     compute_cores: NonZeroU32::new(2),
///     on_chip_sram_bytes: SramCapacityBytes::new(8192),
///     max_resident_tiles_per_core: None,
/// };
/// assert_eq!(sram_resident_tiles(input), Some(4));
/// ```
#[must_use]
pub fn sram_resident_tiles(input: TilePlanInput) -> Option<u32> {
    let cores = input.compute_cores?;
    let by_sram = input
        .on_chip_sram_bytes
        .resident_tiles(input.sram_bytes_per_tile);
    let by_slots = input.max_resident_tiles_per_core.map(NonZeroU32::get);
    let per_unit = match (by_sram, by_slots) {
        (Some(s), Some(t)) => s.min(t),
        (Some(s), None) => s,
        (None, Some(t)) => t,
        (None, None) => return None,
    };
    let total = u64::from(per_unit).saturating_mul(u64::from(cores.get()));
    Some(u32::try_from(total).unwrap_or(u32::MAX))
}

/// Plan a tiled batch for a TPU topology snapshot, attaching `core_count` as
/// the device-wide resident-tile hint when reported (`> 0`).
#[must_use]
pub fn plan_tpu_batch(
    topology: &TpuTopology,
    tile_elements: u32,
    work_items: u64,
) -> Option<TileLaunchShape> {
    let mut shape = plan_tile_batch(tile_elements, work_items)?;
    let cores = topology.core_count();
    if cores > 0 {
        shape.resident_tiles = Some(cores);
    }
    Some(shape)
}

/// Plan a tiled batch combining [`plan_tile_batch`] with device-wide SRAM
/// residency from [`sram_resident_tiles`].
#[must_use]
pub fn plan_sram_tile_batch(input: TilePlanInput, work_items: u64) -> Option<TileLaunchShape> {
    let mut shape = plan_tile_batch(input.tile_elements, work_items)?;
    shape.resident_tiles = sram_resident_tiles(input);
    Some(shape)
}

#[cfg(test)]
mod tests {
    use super::*;
    use themis::TpuDeviceProperties;

    #[test]
    fn tile_batch_rejects_zero_and_caps_correctly() {
        assert_eq!(plan_tile_batch(0, 100), None);
        let shape = plan_tile_batch(128, 1000).expect("valid tile batch");
        assert_eq!(shape.batch_tiles, 8);
        assert_eq!(shape.tile_elements, 128);
        assert_eq!(shape.resident_tiles, None);
    }

    #[test]
    fn sram_residency_returns_none_without_constraints() {
        let unconstrained = TilePlanInput {
            sram_bytes_per_tile: TileBytes::new(0),
            tile_elements: 64,
            compute_cores: NonZeroU32::new(8),
            on_chip_sram_bytes: SramCapacityBytes::UNKNOWN,
            max_resident_tiles_per_core: None,
        };
        assert_eq!(sram_resident_tiles(unconstrained), None);

        let bounded = TilePlanInput {
            sram_bytes_per_tile: TileBytes::new(16 * 1024),
            tile_elements: 64,
            compute_cores: NonZeroU32::new(4),
            on_chip_sram_bytes: SramCapacityBytes::new(128 * 1024),
            max_resident_tiles_per_core: NonZeroU32::new(6),
        };
        // min(128 KiB / 16 KiB = 8, slot cap = 6) * 4 cores = 24.
        assert_eq!(sram_resident_tiles(bounded), Some(24));

        let batch = plan_sram_tile_batch(bounded, 1000).expect("valid sram tile batch");
        assert_eq!(batch.batch_tiles, 16);
        assert_eq!(batch.resident_tiles, Some(24));
    }

    #[test]
    fn reported_saturation_is_distinct_from_unknown_and_insufficient() {
        let mut input = TilePlanInput {
            sram_bytes_per_tile: TileBytes::new(1),
            tile_elements: 1,
            compute_cores: NonZeroU32::new(1),
            on_chip_sram_bytes: SramCapacityBytes::new(usize::MAX),
            max_resident_tiles_per_core: None,
        };
        assert_eq!(sram_resident_tiles(input), Some(u32::MAX));
        input.on_chip_sram_bytes = SramCapacityBytes::new(1);
        input.sram_bytes_per_tile = TileBytes::new(2);
        assert_eq!(sram_resident_tiles(input), Some(0));
        input.sram_bytes_per_tile = TileBytes::ZERO;
        assert_eq!(sram_resident_tiles(input), None);
        input.max_resident_tiles_per_core = NonZeroU32::new(7);
        assert_eq!(sram_resident_tiles(input), Some(7));
        input.compute_cores = None;
        assert_eq!(sram_resident_tiles(input), None);
    }

    #[test]
    fn tpu_batch_attaches_core_count_when_reported() {
        let reported = TpuTopology::from_provider(TpuDeviceProperties {
            core_count: 8,
            hbm_bytes_per_core: 32 * 1024 * 1024 * 1024,
        });
        let shape = plan_tpu_batch(&reported, 256, 1025).expect("valid tpu plan");
        assert_eq!(shape.batch_tiles, 5);
        assert_eq!(shape.resident_tiles, Some(8));

        let unknown = TpuTopology::from_provider(TpuDeviceProperties {
            core_count: 0,
            hbm_bytes_per_core: 0,
        });
        let shape_unknown = plan_tpu_batch(&unknown, 256, 1025).expect("valid tpu plan");
        assert_eq!(shape_unknown.resident_tiles, None);
    }

    #[test]
    fn sram_resident_tiles_saturates_to_u32_max_instead_of_none() {
        let huge = TilePlanInput {
            compute_cores: NonZeroU32::new(4),
            on_chip_sram_bytes: SramCapacityBytes::new(usize::MAX),
            sram_bytes_per_tile: TileBytes::new(1),
            max_resident_tiles_per_core: None,
            tile_elements: 1,
        };
        assert_eq!(sram_resident_tiles(huge), Some(u32::MAX));
    }
}
