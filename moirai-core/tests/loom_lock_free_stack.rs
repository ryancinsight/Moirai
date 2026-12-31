//! Loom model of `LockFreeStack`'s generation-tagged dual-freelist orderings.
//!
//! Mirrors the production `moirai_core::pool::LockFreeStack` protocol:
//! - `push_list`: `Relaxed` head load + `Relaxed` `node.next` store + `Release`/`Relaxed` CAS
//! - `pop_list`: `Acquire` head load + `Relaxed` `node.next` load + `Acquire`/`Acquire` CAS
//! - `push`: pop free slot -> write payload (`UnsafeCell`) -> `len += 1 (Relaxed)` -> push occupied
//! - `pop`: pop occupied slot -> `len -= 1 (Relaxed)` -> read payload (`UnsafeCell`) -> push free
//!
//! Verifies under all thread interleavings that:
//! 1. Concurrent push/pop never triggers a data race on `UnsafeCell` slot payloads
//!    (even across full-stack slot reuse).
//! 2. Every pushed value is popped at most once and no pushed value is lost.
//! 3. `len` never underflows (`<= capacity`) and settles to the exact remaining count.
//!
//! Run with:
//! `RUSTFLAGS="--cfg loom" cargo test -p moirai-core --test loom_lock_free_stack --release`

#![cfg(loom)]

use loom::cell::UnsafeCell;
use loom::sync::Arc;
use loom::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};
use loom::thread;

const SENTINEL: u32 = u32::MAX;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
struct PackedState {
    index: u32,
    generation: u32,
}

impl PackedState {
    #[allow(clippy::cast_possible_truncation)]
    fn from_u64(val: u64) -> Self {
        Self {
            index: val as u32,
            generation: (val >> 32) as u32,
        }
    }

    fn to_u64(self) -> u64 {
        u64::from(self.index) | (u64::from(self.generation) << 32)
    }
}

struct Node {
    data: UnsafeCell<usize>,
    next: AtomicU32,
}

struct ModelStack {
    nodes: Vec<Node>,
    occupied_head: AtomicU64,
    free_head: AtomicU64,
    len: AtomicUsize,
}

impl ModelStack {
    fn with_capacity(capacity: usize) -> Self {
        let mut nodes = Vec::with_capacity(capacity);
        for i in 0..capacity {
            let next = if i + 1 < capacity {
                u32::try_from(i + 1).expect("capacity fits u32")
            } else {
                SENTINEL
            };
            nodes.push(Node {
                data: UnsafeCell::new(0),
                next: AtomicU32::new(next),
            });
        }
        Self {
            nodes,
            occupied_head: AtomicU64::new(
                PackedState {
                    index: SENTINEL,
                    generation: 0,
                }
                .to_u64(),
            ),
            free_head: AtomicU64::new(
                PackedState {
                    index: if capacity > 0 { 0 } else { SENTINEL },
                    generation: 0,
                }
                .to_u64(),
            ),
            len: AtomicUsize::new(0),
        }
    }

    fn push_list(&self, head: &AtomicU64, index: u32) {
        let mut current_val = head.load(Ordering::Relaxed);
        loop {
            let state = PackedState::from_u64(current_val);
            self.nodes[index as usize]
                .next
                .store(state.index, Ordering::Relaxed);
            let new_state = PackedState {
                index,
                generation: state.generation.wrapping_add(1),
            };
            match head.compare_exchange_weak(
                current_val,
                new_state.to_u64(),
                Ordering::Release,
                Ordering::Relaxed,
            ) {
                Ok(_) => break,
                Err(actual) => current_val = actual,
            }
        }
    }

    fn pop_list(&self, head: &AtomicU64) -> Option<u32> {
        let mut current_val = head.load(Ordering::Acquire);
        loop {
            let state = PackedState::from_u64(current_val);
            if state.index == SENTINEL {
                return None;
            }
            let next = self.nodes[state.index as usize]
                .next
                .load(Ordering::Relaxed);
            let new_state = PackedState {
                index: next,
                generation: state.generation.wrapping_add(1),
            };
            match head.compare_exchange_weak(
                current_val,
                new_state.to_u64(),
                Ordering::Acquire,
                Ordering::Acquire,
            ) {
                Ok(_) => return Some(state.index),
                Err(actual) => current_val = actual,
            }
        }
    }

    fn push(&self, value: usize) -> Result<(), usize> {
        if let Some(index) = self.pop_list(&self.free_head) {
            self.nodes[index as usize].data.with_mut(|ptr| {
                // SAFETY: exclusive ownership transferred via free_head pop.
                unsafe { *ptr = value };
            });
            self.len.fetch_add(1, Ordering::Relaxed);
            self.push_list(&self.occupied_head, index);
            Ok(())
        } else {
            Err(value)
        }
    }

    fn pop(&self) -> Option<usize> {
        if let Some(index) = self.pop_list(&self.occupied_head) {
            let prev = self.len.fetch_sub(1, Ordering::Relaxed);
            assert!(prev > 0, "len must never underflow on pop");
            let value = self.nodes[index as usize].data.with(|ptr| {
                // SAFETY: exclusive ownership transferred via occupied_head pop.
                unsafe { *ptr }
            });
            self.push_list(&self.free_head, index);
            Some(value)
        } else {
            None
        }
    }
}

#[test]
fn concurrent_push_pop_and_slot_reuse_are_race_free() {
    let mut builder = loom::model::Builder::new();
    builder.preemption_bound = Some(3);
    builder.check(|| {
        // Capacity 1 forces every second push to reuse the exact same slot.
        let stack = Arc::new(ModelStack::with_capacity(1));
        assert!(stack.push(11).is_ok());

        let s1 = Arc::clone(&stack);
        let t1 = thread::spawn(move || {
            let popped = s1.pop();
            let pushed = s1.push(22).is_ok();
            (popped, pushed)
        });

        let s2 = Arc::clone(&stack);
        let t2 = thread::spawn(move || {
            let popped = s2.pop();
            let pushed = s2.push(33).is_ok();
            (popped, pushed)
        });

        let (p1, ok1) = t1.join().expect("t1 joins");
        let (p2, ok2) = t2.join().expect("t2 joins");

        let mut seen = Vec::new();
        if let Some(v) = p1 {
            seen.push(v);
        }
        if let Some(v) = p2 {
            seen.push(v);
        }
        while let Some(v) = stack.pop() {
            seen.push(v);
        }

        let mut expected = vec![11];
        if ok1 {
            expected.push(22);
        }
        if ok2 {
            expected.push(33);
        }
        seen.sort_unstable();
        expected.sort_unstable();
        assert_eq!(
            seen, expected,
            "values must be conserved with no loss or duplication"
        );
        assert_eq!(stack.len.load(Ordering::Relaxed), 0);
    });
}

#[test]
fn two_element_release_sequence_across_concurrent_pops() {
    // Exercises the subtle C++20 release-sequence case across distinct threads
    // without a main-thread `thread::spawn` happens-before shortcut:
    // T1 pushes A (Release), T2 pushes B (Release RMW on occupied_head),
    // T3 pops the top (Acquire RMW) and T4 pops the remaining element
    // (Acquire load of T3's RMW). Under every interleaving where T1 pushes A
    // before T2 pushes B and T3/T4 pop them, T4 must synchronize with T1's
    // payload write to A with no data race on `UnsafeCell`.
    let mut builder = loom::model::Builder::new();
    builder.preemption_bound = Some(2);
    builder.check(|| {
        let stack = Arc::new(ModelStack::with_capacity(2));

        let s1 = Arc::clone(&stack);
        let t1 = thread::spawn(move || {
            assert!(s1.push(101).is_ok());
        });

        let s2 = Arc::clone(&stack);
        let t2 = thread::spawn(move || {
            assert!(s2.push(202).is_ok());
        });

        let s3 = Arc::clone(&stack);
        let t3 = thread::spawn(move || s3.pop());

        let s4 = Arc::clone(&stack);
        let t4 = thread::spawn(move || s4.pop());

        t1.join().expect("t1 joins");
        t2.join().expect("t2 joins");
        let p3 = t3.join().expect("t3 joins");
        let p4 = t4.join().expect("t4 joins");

        let mut seen = Vec::new();
        if let Some(v) = p3 {
            seen.push(v);
        }
        if let Some(v) = p4 {
            seen.push(v);
        }
        while let Some(v) = stack.pop() {
            seen.push(v);
        }
        seen.sort_unstable();
        assert_eq!(seen, vec![101, 202]);
        assert_eq!(stack.len.load(Ordering::Relaxed), 0);
    });
}
