//! Serial oracles for the fallible operators: on a healthy executor each
//! `try_` form under [`Parallel`] returns `Ok` with what the plain sequential
//! loop computes.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use crate::{
    Parallel, Sequential, for_each_index_with_state, try_enumerate_mut_with, try_enumerate_with,
    try_fold_reduce_with, try_for_each_index_with, try_for_each_index_with_state,
    try_for_each_mut_with, try_for_each_with, try_map_collect_index_with, try_map_collect_mut_with,
    try_map_collect_with, try_map_reduce_with, try_reduce_index_with, try_scope,
};

const LEN: usize = 10_007;

fn data() -> Vec<u64> {
    (0..LEN as u64).map(|value| value * 3 + 1).collect()
}

#[test]
fn element_wise_operators_match_a_serial_loop() {
    let data = data();
    let serial: u64 = data.iter().sum();

    let sum = AtomicU64::new(0);
    try_for_each_with::<Parallel, _, _>(&data, |&value| {
        sum.fetch_add(value, Ordering::Relaxed);
    })
    .expect("healthy executor");
    assert_eq!(sum.load(Ordering::Relaxed), serial);

    let weighted = AtomicU64::new(0);
    try_enumerate_with::<Parallel, _, _>(&data, |index, &value| {
        weighted.fetch_add(index as u64 * value, Ordering::Relaxed);
    })
    .expect("healthy executor");
    let serial_weighted: u64 = data
        .iter()
        .enumerate()
        .map(|(index, &value)| index as u64 * value)
        .sum();
    assert_eq!(weighted.load(Ordering::Relaxed), serial_weighted);

    let visits: Vec<AtomicUsize> = (0..LEN).map(|_| AtomicUsize::new(0)).collect();
    try_for_each_index_with::<Parallel, _>(LEN, |index| {
        visits[index].fetch_add(1, Ordering::Relaxed);
    })
    .expect("healthy executor");
    assert!(visits.iter().all(|seen| seen.load(Ordering::Relaxed) == 1));
}

#[test]
fn mutable_operators_match_a_serial_loop() {
    let mut parallel = data();
    try_for_each_mut_with::<Parallel, _, _>(&mut parallel, |value| *value *= 2)
        .expect("healthy executor");
    try_enumerate_mut_with::<Parallel, _, _>(&mut parallel, |index, value| {
        *value += index as u64;
    })
    .expect("healthy executor");

    let mut serial = data();
    for (index, value) in serial.iter_mut().enumerate() {
        *value = *value * 2 + index as u64;
    }
    assert_eq!(parallel, serial);
}

#[test]
fn reductions_match_a_serial_loop() {
    let data = data();
    let serial: u64 = data.iter().map(|value| value % 97).sum();

    assert_eq!(
        try_map_reduce_with::<Parallel, _, _, _, _>(&data, 0, |value| value % 97, |a, b| a + b),
        Ok(serial)
    );
    assert_eq!(
        try_reduce_index_with::<Parallel, _, _, _>(LEN, 0, |index| data[index] % 97, |a, b| a + b),
        Ok(serial)
    );
    assert_eq!(
        try_fold_reduce_with::<Parallel, _, _, _, _>(
            LEN,
            || 0_u64,
            |acc, index| acc + data[index] % 97,
            |a, b| a + b
        ),
        Ok(serial)
    );
}

#[test]
fn collectors_match_a_serial_loop() {
    let data = data();
    let serial: Vec<u64> = data.iter().map(|value| value ^ 0x5a).collect();

    assert_eq!(
        try_map_collect_with::<Parallel, _, _, _>(&data, |value| value ^ 0x5a),
        Ok(serial.clone())
    );
    assert_eq!(
        try_map_collect_index_with::<Parallel, _, _>(LEN, |index| data[index] ^ 0x5a),
        Ok(serial.clone())
    );
    let mut source = data.clone();
    assert_eq!(
        try_map_collect_mut_with::<Parallel, _, _, _>(&mut source, |_, value| {
            *value ^= 0x5a;
            *value
        }),
        Ok(serial.clone())
    );
    assert_eq!(source, serial);
}

#[test]
fn scope_matches_a_serial_loop() {
    let data = data();
    let sum = AtomicU64::new(0);
    let answer = try_scope(|scope| {
        for chunk in data.chunks(1_000) {
            let sum = &sum;
            scope.spawn(move || {
                sum.fetch_add(chunk.iter().sum::<u64>(), Ordering::Relaxed);
            });
        }
        "done"
    });
    assert_eq!(answer, Ok("done"));
    assert_eq!(sum.load(Ordering::Relaxed), data.iter().sum::<u64>());
}

#[test]
fn chunk_operators_match_a_serial_loop() {
    use crate::{
        TryChunkBuffersError, try_for_each_chunk_buffers_mut_enumerated_with,
        try_for_each_chunk_mut_enumerated_with, try_for_each_chunk_mut_with,
        try_for_each_chunk_mut_with_state, try_for_each_chunk_pair_mut_enumerated_with,
        try_for_each_chunk_quad_mut_enumerated_with, try_for_each_chunk_triple_mut_enumerated_with,
    };
    let serial: Vec<u64> = (0..LEN as u64).map(|index| index / 64).collect();

    let mut parallel = vec![0_u64; LEN];
    try_for_each_chunk_mut_enumerated_with::<Parallel, _, _>(&mut parallel, 64, |chunk, run| {
        run.fill(chunk as u64);
    })
    .expect("healthy executor");
    assert_eq!(parallel, serial);

    let mut doubled = serial.clone();
    try_for_each_chunk_mut_with::<Parallel, _, _>(&mut doubled, 64, |run| {
        run.iter_mut().for_each(|value| *value *= 2);
    })
    .expect("healthy executor");
    try_for_each_chunk_mut_with_state::<Parallel, _, _, _, _>(
        &mut doubled,
        64,
        || 1_u64,
        |one, run| run.iter_mut().for_each(|value| *value += *one),
    )
    .expect("healthy executor");
    assert!(doubled.iter().zip(&serial).all(|(d, s)| *d == s * 2 + 1));

    let (mut a, mut b, mut c, mut d) = (
        vec![0_u64; LEN],
        vec![0_u64; LEN],
        vec![0_u64; LEN],
        vec![0_u64; LEN],
    );
    try_for_each_chunk_pair_mut_enumerated_with::<Parallel, _, _, _>(
        &mut a,
        &mut b,
        64,
        |chunk, x, y| {
            x.fill(chunk as u64);
            y.fill(chunk as u64);
        },
    )
    .expect("healthy executor");
    try_for_each_chunk_triple_mut_enumerated_with::<Parallel, _, _, _, _>(
        &mut a,
        &mut b,
        &mut c,
        64,
        |chunk, _, _, z| z.fill(chunk as u64),
    )
    .expect("healthy executor");
    try_for_each_chunk_quad_mut_enumerated_with::<Parallel, _, _, _, _, _>(
        &mut a,
        &mut b,
        &mut c,
        &mut d,
        64,
        |chunk, _, _, _, w| w.fill(chunk as u64),
    )
    .expect("healthy executor");
    for buffer in [&a, &b, &c, &d] {
        assert_eq!(buffer, &serial);
    }

    let mut left = vec![0_u64; LEN];
    let mut right = vec![0_u64; LEN];
    try_for_each_chunk_buffers_mut_enumerated_with::<Parallel, _, _, 2>(
        [&mut left, &mut right],
        64,
        |chunk, [x, y]| {
            x.fill(chunk as u64);
            y.fill(chunk as u64);
        },
    )
    .expect("healthy executor");
    assert_eq!(left, serial);
    assert_eq!(right, serial);
    let mut short = vec![0_u64; 3];
    assert!(matches!(
        try_for_each_chunk_buffers_mut_enumerated_with::<Parallel, _, _, 2>(
            [&mut left, &mut short],
            64,
            |_, _| {}
        ),
        Err(TryChunkBuffersError::Buffers(_))
    ));
    assert_eq!(
        try_for_each_chunk_buffers_mut_enumerated_with::<Parallel, _, _, 2>(
            [&mut left, &mut right],
            64,
            |chunk, _| assert_ne!(chunk, 100, "chunk failed"),
        ),
        Err(TryChunkBuffersError::Executor(
            crate::ExecutorError::SpawnFailed(crate::TaskError::Panicked)
        ))
    );
}

#[test]
fn unit_task_and_partition_operators_match_a_serial_loop() {
    use crate::melinoe_ext::{try_par_partition_for_each, try_par_partition_map};
    use crate::{
        try_for_each_unit_task_many_mut_with, try_for_each_unit_task_mut_with,
        try_for_each_unit_task_pair_mut_with, try_for_each_unit_task_range_with,
        try_for_each_unit_task_triple_mut_with,
    };
    const UNITS: usize = 4_096;
    let serial: Vec<u64> = (0..UNITS as u64 * 2).map(|index| index / 2).collect();
    let fill = |first_unit: usize, run: &mut [u64]| {
        for (offset, value) in run.iter_mut().enumerate() {
            *value = (first_unit + offset / 2) as u64;
        }
    };

    let mut single = vec![0_u64; UNITS * 2];
    try_for_each_unit_task_mut_with::<Parallel, _, _, _, _>(
        &mut single,
        2,
        16,
        || (),
        |(), first, run| fill(first, run),
    )
    .expect("healthy executor");
    assert_eq!(single, serial);

    let (mut a, mut b, mut c) = (
        vec![0_u64; UNITS * 2],
        vec![0_u64; UNITS * 2],
        vec![0_u64; UNITS * 2],
    );
    try_for_each_unit_task_pair_mut_with::<Parallel, _, _, _, _, _>(
        &mut a,
        &mut b,
        2,
        32,
        || (),
        |(), first, x, y| {
            fill(first, x);
            fill(first, y);
        },
    )
    .expect("healthy executor");
    try_for_each_unit_task_triple_mut_with::<Parallel, _, _, _, _, _, _>(
        &mut a,
        &mut b,
        &mut c,
        2,
        48,
        || (),
        |(), first, _, _, z| fill(first, z),
    )
    .expect("healthy executor");
    for buffer in [&a, &b, &c] {
        assert_eq!(buffer, &serial);
    }
    let mut many = [vec![0_u64; UNITS * 2], vec![0_u64; UNITS * 2]];
    let [m0, m1] = &mut many;
    try_for_each_unit_task_many_mut_with::<Parallel, _, _, _, _, 2>(
        [m0.as_mut_slice(), m1.as_mut_slice()],
        2,
        32,
        || (),
        |(), first, [x, y]| {
            fill(first, x);
            fill(first, y);
        },
    )
    .expect("healthy executor");
    assert_eq!(many[0], serial);
    assert_eq!(many[1], serial);

    let visits: Vec<AtomicUsize> = (0..UNITS).map(|_| AtomicUsize::new(0)).collect();
    try_for_each_unit_task_range_with::<Parallel, _, _, _>(
        UNITS,
        8,
        || (),
        |(), first, count| {
            for seen in &visits[first..first + count] {
                seen.fetch_add(1, Ordering::Relaxed);
            }
        },
    )
    .expect("healthy executor");
    assert!(visits.iter().all(|seen| seen.load(Ordering::Relaxed) == 1));

    let mut source: Vec<u64> = (0..LEN as u64).collect();
    let cells = melinoe::MelinoeCell::from_mut_slice(&mut source);
    let sums = try_par_partition_map(cells, 100, |_, shard| shard.iter().sum::<u64>())
        .expect("healthy executor");
    let serial_sums: Vec<u64> = (0..LEN as u64)
        .collect::<Vec<_>>()
        .chunks(100)
        .map(|c| c.iter().sum())
        .collect();
    assert_eq!(sums, serial_sums);
    let cells = melinoe::MelinoeCell::from_mut_slice(&mut source);
    try_par_partition_for_each(cells, 100, |_, mut shard| {
        for value in shard.iter_mut() {
            *value += 1;
        }
    })
    .expect("healthy executor");
    assert_eq!(source, (1..=LEN as u64).collect::<Vec<_>>());
}

#[test]
fn unit_task_and_partition_operators_report_a_scheduled_panic() {
    use crate::melinoe_ext::{try_par_partition_for_each, try_par_partition_map};
    use crate::{ExecutorError, TaskError, try_for_each_unit_task_mut_with};
    let panicked = Err(ExecutorError::SpawnFailed(TaskError::Panicked));

    let mut rows = vec![0_u64; 1 << 20];
    assert_eq!(
        try_for_each_unit_task_mut_with::<Parallel, _, _, _, _>(
            &mut rows,
            2,
            16,
            || (),
            |(), first_unit, _| assert_ne!(first_unit, 0, "unit task failed"),
        ),
        panicked
    );

    let mut source: Vec<u64> = (0..LEN as u64).collect();
    let cells = melinoe::MelinoeCell::from_mut_slice(&mut source);
    assert_eq!(
        try_par_partition_for_each(cells, 100, |first, _| assert_ne!(
            first, 500,
            "shard failed"
        )),
        panicked
    );
    let cells = melinoe::MelinoeCell::from_mut_slice(&mut source);
    assert_eq!(
        try_par_partition_map(cells, 100, |first, _| {
            assert_ne!(first, 500, "shard failed");
            first
        })
        .map(|values| values.len()),
        panicked.map(|()| 0)
    );
}

#[test]
fn for_each_index_with_state_visits_every_index_and_reuses_state() {
    let seq_inits = AtomicUsize::new(0);
    let seq_sum = AtomicU64::new(0);
    for_each_index_with_state::<Sequential, _, _, _>(
        16,
        || {
            seq_inits.fetch_add(1, Ordering::Relaxed);
            1_u64
        },
        |acc, i| {
            seq_sum.fetch_add(i as u64 + *acc, Ordering::Relaxed);
            *acc = 1;
        },
    );
    assert_eq!(seq_inits.load(Ordering::Relaxed), 1);
    assert_eq!(
        seq_sum.load(Ordering::Relaxed),
        (0..16).map(|i| i + 1).sum::<u64>()
    );

    let visits: Vec<AtomicUsize> = (0..LEN).map(|_| AtomicUsize::new(0)).collect();
    let par_inits = AtomicUsize::new(0);
    try_for_each_index_with_state::<Parallel, _, _, _>(
        LEN,
        || {
            par_inits.fetch_add(1, Ordering::Relaxed);
            0_usize
        },
        |seen, i| {
            *seen += 1;
            visits[i].fetch_add(1, Ordering::Relaxed);
        },
    )
    .expect("healthy executor");
    assert!(par_inits.load(Ordering::Relaxed) >= 1);
    assert!(visits.iter().all(|v| v.load(Ordering::Relaxed) == 1));

    let empty_inits = AtomicUsize::new(0);
    for_each_index_with_state::<Parallel, _, _, _>(
        0,
        || empty_inits.fetch_add(1, Ordering::Relaxed),
        |_, _| panic!("empty input must not invoke closure"),
    );
    assert_eq!(empty_inits.load(Ordering::Relaxed), 0);
}
