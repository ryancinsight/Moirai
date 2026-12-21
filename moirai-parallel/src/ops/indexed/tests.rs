//! Serial oracles for the fallible operators: on a healthy executor each
//! `try_` form under [`Parallel`] returns `Ok` with what the plain sequential
//! loop computes.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use crate::{
    Parallel, try_enumerate_mut_with, try_enumerate_with, try_fold_reduce_with,
    try_for_each_index_with, try_for_each_mut_with, try_for_each_with, try_map_collect_index_with,
    try_map_collect_mut_with, try_map_collect_with, try_map_reduce_with, try_reduce_index_with,
    try_scope,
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
