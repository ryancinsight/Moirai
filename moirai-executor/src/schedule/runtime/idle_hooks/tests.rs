use super::{HookRegistry, IdleHookRegistrationError, MAX_IDLE_HOOKS};
use std::{cell::RefCell, panic::catch_unwind, sync::Arc};

thread_local! {
    static CALLS: RefCell<Vec<usize>> = const { RefCell::new(Vec::new()) };
    static ACTIVE_REGISTRY: RefCell<Option<Arc<HookRegistry>>> = const { RefCell::new(None) };
}

fn first() {
    CALLS.with_borrow_mut(|calls| calls.push(1));
}

fn second() {
    CALLS.with_borrow_mut(|calls| calls.push(2));
}

fn take_calls() -> Vec<usize> {
    CALLS.with_borrow_mut(std::mem::take)
}

#[test]
fn empty_snapshot_calls_nothing() {
    let registry = HookRegistry::new();
    assert!(take_calls().is_empty());
    registry.run();
    assert!(take_calls().is_empty());
}

#[test]
fn capacity_rejection_preserves_order_and_duplicates() {
    let registry = HookRegistry::new();
    for slot in 0..MAX_IDLE_HOOKS {
        let hook = if slot % 2 == 0 { first } else { second };
        assert_eq!(registry.register(hook), Ok(()));
    }
    assert_eq!(
        registry.register(second),
        Err(IdleHookRegistrationError::CapacityExhausted)
    );
    let expected: Vec<_> = (0..MAX_IDLE_HOOKS).map(|slot| slot % 2 + 1).collect();
    registry.run();
    assert_eq!(take_calls(), expected);
    registry.run();
    assert_eq!(take_calls(), expected);
}

#[test]
fn reentrant_registration_appears_only_in_later_snapshots() {
    fn register_second() {
        first();
        ACTIVE_REGISTRY.with_borrow(|registry| {
            assert_eq!(
                registry
                    .as_ref()
                    .expect("test registry is installed")
                    .register(second),
                Ok(())
            );
        });
    }

    let registry = Arc::new(HookRegistry::new());
    ACTIVE_REGISTRY.with_borrow_mut(|active| *active = Some(Arc::clone(&registry)));
    assert_eq!(registry.register(register_second), Ok(()));
    registry.run();
    assert_eq!(take_calls(), [1]);
    registry.run();
    assert_eq!(take_calls(), [1, 2]);
    registry.run();
    assert_eq!(take_calls(), [1, 2, 2]);
    ACTIVE_REGISTRY.with_borrow_mut(|active| *active = None);
}

#[test]
fn panic_stops_snapshot_without_poisoning_registration() {
    fn panic_after_first() {
        first();
        panic!("hook failure");
    }

    let registry = HookRegistry::new();
    assert_eq!(registry.register(panic_after_first), Ok(()));
    assert_eq!(registry.register(second), Ok(()));
    let panic = catch_unwind(|| registry.run()).expect_err("callback panic propagates");
    assert_eq!(panic.downcast_ref::<&str>(), Some(&"hook failure"));
    assert_eq!(take_calls(), [1]);
    assert!(!registry.hooks.is_poisoned());
    assert_eq!(registry.register(second), Ok(()));
    assert_eq!(
        registry
            .hooks
            .lock()
            .expect("callback held no registry lock")
            .hooks
            .iter()
            .flatten()
            .count(),
        3
    );
}

#[test]
fn register_once_deduplicates_and_consumes_one_slot() {
    let registry = HookRegistry::new();
    assert_eq!(registry.register_once(first), Ok(true));
    assert_eq!(registry.register_once(first), Ok(false));
    assert_eq!(registry.register_once(second), Ok(true));
    assert_eq!(registry.register_once(second), Ok(false));
    assert_eq!(
        registry.lock().hooks.iter().flatten().count(),
        2,
        "re-registering the same hook must consume only one slot"
    );
    registry.run();
    assert_eq!(take_calls(), [1, 2]);
}

#[test]
fn register_once_returns_false_even_when_registry_is_full_if_already_present() {
    let registry = HookRegistry::new();
    assert_eq!(registry.register_once(first), Ok(true));
    for _ in 1..MAX_IDLE_HOOKS {
        assert_eq!(registry.register(second), Ok(()));
    }
    assert_eq!(registry.register_once(first), Ok(false));
    fn third() {}
    assert_eq!(
        registry.register_once(third),
        Err(IdleHookRegistrationError::CapacityExhausted)
    );
}

#[test]
fn scoped_guard_releases_slot_for_reuse_and_ignores_reoccupied_slot() {
    let registry = Arc::new(HookRegistry::new());
    let (slot, generation) = registry
        .register_scoped_slot(first)
        .expect("slot available");
    let guard = super::IdleHookGuard {
        slot,
        generation,
        target: Some(Arc::clone(&registry)),
    };
    registry.run();
    assert_eq!(take_calls(), [1]);

    drop(guard);
    assert_eq!(registry.lock().hooks.iter().flatten().count(), 0);
    registry.run();
    assert!(take_calls().is_empty());

    // Reoccupy the freed slot and confirm a stale generation cannot clear it.
    let (reused_slot, reused_gen) = registry
        .register_scoped_slot(second)
        .expect("freed slot is reusable");
    assert_eq!(reused_slot, slot);
    assert_ne!(reused_gen, generation);
    registry.unregister_slot(slot, generation);
    registry.run();
    assert_eq!(take_calls(), [2]);
}
