//! Check that the GPU facade and runtime share the exact integer byte quantity.
#![cfg(feature = "gpu")]

use core::num::NonZeroU32;
use moirai::{SramCapacityBytes, TileBytes, TilePlanInput, sram_resident_tiles};
use moirai_core::bytes::{ByteSize, byte_count_u64, try_byte_size};

#[test]
fn sram_plan_uses_the_runtime_quantity_without_rounding() {
    let count = if usize::BITS == 64 {
        (1_u64 << 53) + 1
    } else {
        u64::from(u32::MAX)
    };
    let bytes = try_byte_size(count).expect("fits the bit representation");
    let capacity = SramCapacityBytes::try_from(bytes).expect("fits the target word");
    let tile = TileBytes::try_from(bytes).expect("whole-byte demand");
    let round_trip = ByteSize::try_from(tile).expect("representable byte count");
    assert_eq!(byte_count_u64(round_trip), Ok(count));
    assert_eq!(
        sram_resident_tiles(TilePlanInput {
            on_chip_sram_bytes: capacity,
            sram_bytes_per_tile: tile,
            tile_elements: 1,
            compute_cores: NonZeroU32::new(3),
            max_resident_tiles_per_core: None,
        }),
        Some(3)
    );
    assert!(TileBytes::try_from(ByteSize::from_base(9)).is_err());
    assert!(SramCapacityBytes::try_from(ByteSize::from_base(7)).is_err());
}
