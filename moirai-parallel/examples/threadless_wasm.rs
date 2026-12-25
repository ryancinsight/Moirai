//! `Parallel` operations exported for a WebAssembly host without threads.
//!
//! `scripts/wasm/threadless.mjs` runs each export in Node. There is one for every
//! place where the crate asks a policy; give a new operator its own. An operator that asks its policy directly, past the target check,
//! traps there because the shared pool cannot start.

use std::sync::atomic::{AtomicU32, Ordering};

use melinoe::cell::MelinoeCell;
use moirai_parallel::melinoe_ext::{par_partition_for_each, par_partition_map};
use moirai_parallel::{
    Parallel, enumerate_mut_with, enumerate_with, fold_reduce_with,
    for_each_chunk_mut_enumerated_with, for_each_chunk_mut_enumerated_with_state,
    for_each_index_with, for_each_index_with_state, for_each_mut_with, for_each_unit_task_mut_with,
    for_each_with, join_with, map_collect_index_with, map_collect_index_with_state,
    map_collect_mut_with, map_collect_with, map_reduce_with, reduce_index_with,
};

const LEN: u32 = 4096;
const UNIT: usize = 16;

fn input() -> Vec<u32> {
    (0..LEN).collect()
}

/// Sum what `run` adds up through its argument.
fn total(run: impl FnOnce(&(dyn Fn(u32) + Send + Sync))) -> u32 {
    let sum = AtomicU32::new(0);
    run(&|value| {
        sum.fetch_add(value, Ordering::Relaxed);
    });
    sum.into_inner()
}

/// Every export returns the sum of `0..LEN`, which Node checks.
macro_rules! exports {
    ($($name:ident => $body:expr;)*) => {
        $(
            #[unsafe(no_mangle)]
            pub extern "C" fn $name() -> u32 {
                $body
            }
        )*
    };
}

exports! {
    join => {
        let (low, high) = join_with::<Parallel, _, _, _, _>(
            || (0..LEN / 2).sum::<u32>(),
            || (LEN / 2..LEN).sum::<u32>(),
        );
        low + high
    };
    each => total(|add| for_each_with::<Parallel, _, _>(&input(), |&v| add(v)));
    each_mut => total(|add| for_each_mut_with::<Parallel, _, _>(&mut input(), |v| add(*v)));
    enumerate => total(|add| {
        enumerate_with::<Parallel, _, _>(&input(), |i, _| add(i as u32));
    });
    enumerate_mut => total(|add| {
        enumerate_mut_with::<Parallel, _, _>(&mut input(), |i, _| add(i as u32));
    });
    index => total(|add| for_each_index_with::<Parallel, _>(LEN as usize, |i| add(i as u32)));
    index_state => total(|add| {
        for_each_index_with_state::<Parallel, _, _, _>(LEN as usize, || (), |(), i| add(i as u32));
    });
    map_reduce => map_reduce_with::<Parallel, _, _, _, _>(&input(), 0, |&v| v, |a, b| a + b);
    fold_reduce => fold_reduce_with::<Parallel, _, _, _, _>(
        LEN as usize,
        || 0,
        |sum, i| sum + i as u32,
        |a, b| a + b,
    );
    reduce_index => reduce_index_with::<Parallel, _, _, _>(
        LEN as usize,
        0,
        |i| i as u32,
        |a, b| a + b,
    );
    collect_slice => map_collect_with::<Parallel, _, _, _>(&input(), |&v| v).iter().sum();
    collect_mut => map_collect_mut_with::<Parallel, _, _, _>(&mut input(), |_, v| *v).iter().sum();
    collect_index => map_collect_index_with::<Parallel, _, _>(LEN as usize, |i| i as u32)
        .iter()
        .sum();
    collect_index_state => map_collect_index_with_state::<Parallel, _, _, _, _>(
        LEN as usize,
        || (),
        |(), i| i as u32,
    )
    .iter()
    .sum();
    chunks => total(|add| {
        for_each_chunk_mut_enumerated_with::<Parallel, _, _>(&mut input(), UNIT, |_, chunk| {
            add(chunk.iter().sum());
        });
    });
    chunks_state => total(|add| {
        for_each_chunk_mut_enumerated_with_state::<Parallel, _, _, _, _>(
            &mut input(),
            UNIT,
            || (),
            |(), _, chunk| add(chunk.iter().sum()),
        );
    });
    // Each unit reports a mebibyte, so that every one becomes its own task.
    unit_tasks => total(|add| {
        for_each_unit_task_mut_with::<Parallel, _, _, _, _>(
            &mut input(),
            UNIT,
            1 << 20,
            || (),
            |(), _, task| add(task.iter().sum()),
        );
    });
    partition => total(|add| {
        let mut cells: Vec<_> = input().into_iter().map(MelinoeCell::new).collect();
        par_partition_for_each(&mut cells, UNIT, |_, shard| add(shard.iter().sum()));
    });
    partition_map => {
        let mut cells: Vec<_> = input().into_iter().map(MelinoeCell::new).collect();
        par_partition_map(&mut cells, UNIT, |_, shard| shard.iter().sum::<u32>())
            .iter()
            .sum()
    };
}
