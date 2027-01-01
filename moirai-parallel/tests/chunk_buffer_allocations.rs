//! Warm allocation contract for homogeneous multi-buffer chunk traversal.

use mnemosyne::counting::{CountingAllocator, measure};
use moirai_parallel::{Parallel, for_each_chunk_buffers_mut_enumerated_with};
use std::alloc::System;

#[global_allocator]
static ALLOCATOR: CountingAllocator<System> = CountingAllocator::new(System);

fn mutate_six_buffers(buffers: [&mut [u64]; 6]) {
    for_each_chunk_buffers_mut_enumerated_with::<Parallel, _, _, 6>(buffers, 256, |_, chunks| {
        for chunk in chunks {
            for value in chunk {
                *value += 1;
            }
        }
    })
    .expect("equal allocation-probe buffers must validate");
}

#[test]
fn warmed_chunk_buffer_traversal_allocates_nothing() {
    let mut buffers = core::array::from_fn::<_, 6, _>(|_| vec![0_u64; 4_096]);
    let [a, b, c, d, e, f] = &mut buffers;
    mutate_six_buffers([a, b, c, d, e, f]);

    let [a, b, c, d, e, f] = &mut buffers;
    let ((), delta) = measure(|| mutate_six_buffers([a, b, c, d, e, f]));
    let allocations = delta.allocations + delta.reallocations;

    assert_eq!(allocations, 0, "warmed provider overhead must be zero");
    assert!(
        buffers.iter().flatten().all(|&value| value == 2),
        "both traversals must mutate every element exactly once"
    );
}
