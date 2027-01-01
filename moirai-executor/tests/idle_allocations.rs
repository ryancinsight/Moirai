//! Dedicated process to observe a cold registry. No scheduler warms it first.
#![cfg(feature = "mnemosyne")]
use mnemosyne::counting::{AllocationDelta, CountingAllocator, measure};
use moirai_executor::{
    IdleHookRegistrationError, MAX_IDLE_HOOKS, register_idle_hook, run_idle_hooks,
};
use std::{
    alloc::System,
    sync::{
        Barrier,
        atomic::{AtomicUsize, Ordering::Relaxed},
    },
};

#[global_allocator]
static ALLOCATOR: CountingAllocator<System> = CountingAllocator::new(System);

static CALLS: AtomicUsize = AtomicUsize::new(0);
fn count() {
    CALLS.fetch_add(1, Relaxed);
}

#[test]
fn cold_snapshot_and_competing_registrations_allocate_nothing() {
    let _trace = tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .without_time()
            .with_test_writer()
            .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
            .finish(),
    );
    let start = tracing::info_span!("arrange").in_scope(|| Barrier::new(MAX_IDLE_HOOKS + 1));
    let act = tracing::info_span!("act").entered();
    let ((), cold) = measure(run_idle_hooks);
    let registrations = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..=MAX_IDLE_HOOKS)
            .map(|_| {
                scope.spawn(|| {
                    start.wait();
                    measure(|| register_idle_hook(count))
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("registration"))
            .collect::<Vec<_>>()
    });
    let ((), full) = measure(run_idle_hooks);
    drop(act);
    let _assert = tracing::info_span!("assert").entered();
    assert_eq!(cold, AllocationDelta::default());
    assert_eq!(full, AllocationDelta::default());
    assert_eq!(CALLS.load(Relaxed), MAX_IDLE_HOOKS);
    assert_eq!(
        registrations.iter().filter(|(r, _)| r.is_ok()).count(),
        MAX_IDLE_HOOKS
    );
    assert_eq!(
        registrations
            .iter()
            .filter(|(r, _)| *r == Err(IdleHookRegistrationError::CapacityExhausted))
            .count(),
        1
    );
    for (_, delta) in registrations {
        assert_eq!(delta, AllocationDelta::default());
    }
}
