//! Fuzz target for shared-queue layout arithmetic.
//!
//! Throws arbitrary sizes, alignments and counts at `layout_total`, the pure
//! check `SharedQueue::{create,open}` rely on, and compares every result with
//! a 128-bit oracle. A panic, overflow or wrong total here would mean a hostile
//! peer can wedge or corrupt queue attachment; each rejection must be a typed
//! `IpcError` instead.
//!
//! Inputs cover the full `usize` range (the arithmetic is O(1), so huge values
//! cost nothing) and, on a second arm, counts placed at `usize::MAX / size`
//! and one either side, so both overflow branches are reached on every run.
//! Alignments run from 1 to twice the queue's header alignment, so the
//! over-alignment rejection is reachable too.

#![no_main]

use moirai_core::ipc::{__FUZZ_IPC_MAX_ALIGN, __FUZZ_IPC_META_SIZE, __fuzz_ipc_layout};

libfuzzer_sys::fuzz_target!(|data: (u64, u64, u8, bool)| {
    let (size_seed, count_seed, align_seed, near_overflow) = data;
    let elem_size = size_seed as usize;
    // 1, 2, 4, ... up to twice the largest accepted alignment.
    let max_shift = (2 * __FUZZ_IPC_MAX_ALIGN).trailing_zeros();
    let elem_align = 1usize << (u32::from(align_seed) % (max_shift + 1));
    let capacity = if near_overflow && elem_size != 0 {
        (usize::MAX / elem_size)
            .wrapping_add((count_seed % 3) as usize)
            .wrapping_sub(1)
    } else {
        count_seed as usize
    };

    let result = __fuzz_ipc_layout(elem_size, elem_align, capacity);

    let total = u128::from(capacity as u64) * u128::from(elem_size as u64)
        + __FUZZ_IPC_META_SIZE as u128;
    let valid = capacity != 0
        && elem_size != 0
        && elem_align <= __FUZZ_IPC_MAX_ALIGN
        && total <= usize::MAX as u128;
    match result {
        Ok(value) => {
            assert!(valid, "accepted an invalid layout");
            assert_eq!(value as u128, total, "wrong layout total");
        }
        Err(error) => {
            assert!(!valid, "rejected a valid layout");
            std::hint::black_box(error);
        }
    }
});
