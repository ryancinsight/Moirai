//! Pointer-identity allocation accounting adapter backed by `mnemosyne::counting`.

use mnemosyne::counting::LedgerAllocator;
#[cfg(feature = "mnemosyne")]
use mnemosyne::counting::LedgerSnapshot;
use std::alloc::System;

#[global_allocator]
static ALLOCATOR: LedgerAllocator<System> = LedgerAllocator::new(System);

#[cfg(feature = "mnemosyne")]
pub(super) use mnemosyne::counting::{DirectLedgerHooks as MnemosyneHooks, FootprintSnapshot};

#[cfg(feature = "mnemosyne")]
pub(super) fn measure<R>(operation: impl FnOnce() -> R) -> (R, FootprintSnapshot) {
    let (output, snapshot) = mnemosyne::counting::measure_ledger(operation);
    assert_snapshot_invariants(&snapshot.global);
    assert_snapshot_invariants(&snapshot.direct);
    (output, snapshot)
}

#[cfg(not(feature = "mnemosyne"))]
pub(super) fn measure<R>(
    operation: impl FnOnce() -> R,
) -> (R, mnemosyne::counting::FootprintSnapshot) {
    mnemosyne::counting::measure_ledger(operation)
}

#[cfg(feature = "mnemosyne")]
fn assert_snapshot_invariants(snapshot: &LedgerSnapshot) {
    let listed = snapshot
        .blocks()
        .iter()
        .fold(0usize, |total, (size, count)| {
            total
                .checked_add(size.checked_mul(*count).expect("block total fits usize"))
                .expect("ledger total fits usize")
        });
    assert_eq!(
        snapshot.retained(),
        isize::try_from(listed).expect("ledger total fits isize"),
        "live-byte balance must equal the pointer-ledger total"
    );
    assert_eq!(
        snapshot.dropped(),
        0,
        "allocation ledger overflowed; increase LEDGER_SLOTS before using the report"
    );
}

#[cfg(feature = "mnemosyne")]
fn print_snapshot(snapshot: &LedgerSnapshot, label: &str, source: &str) {
    let blocks = snapshot
        .blocks()
        .iter()
        .map(|(size, count)| format!("{size}x{count}"))
        .collect::<Vec<_>>()
        .join(" ");
    println!(
        "  {label:<28} {source:<17} allocs {:>5}  peak {:>10}  retained {:>10}  blocks: {blocks}",
        snapshot.allocations(),
        snapshot.peak(),
        snapshot.retained()
    );
}

#[cfg(feature = "mnemosyne")]
pub(super) fn footprint_window<R>(
    label: &str,
    operation: impl FnOnce() -> R,
) -> (R, FootprintSnapshot) {
    let (output, snapshot) = measure(operation);
    print_snapshot(&snapshot.global, label, "global");
    print_snapshot(&snapshot.direct, label, "Mnemosyne direct");
    (output, snapshot)
}
