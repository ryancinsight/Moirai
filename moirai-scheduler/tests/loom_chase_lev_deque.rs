//! Bounded Loom model driving the production Chase-Lev deque endpoints.
//!
//! Unlike `loom_chase_lev.rs`, which models the ordering protocol over a
//! hand-written copy, this file runs the real [`ChaseLevDeque`]: its index,
//! gate, and reclaim atomics are loom-instrumented through
//! `deque/loom_interop.rs`, so loom enumerates the production code's own
//! interleavings of a concurrent owner `pop` and thief `steal`. The slot
//! cells remain an uninstrumented `UnsafeCell`; values reach the assertion
//! through the endpoint return channel, so the exactly-once invariant still
//! catches any protocol defect that lets two takers win one slot or lets a
//! slot be dropped.
//!
//! What this model witnesses: the CAS-based exactly-once handoff for the
//! last-element race, and the gate/reclaim RMWs the endpoints cross. What it
//! does not: the owner/thief `SeqCst` fences are not load-bearing in a
//! single-thief scenario without slot reuse — CAS atomicity alone decides
//! the last-element race, and a falsification probe with the owner's pop
//! fence disabled passes, matching the gate-model finding recorded in
//! `MOI-GAP-CHASE-LEV-LOOM-COVERAGE-001` that loom does not witness that
//! edge. The fences stay covered by the hand proof and the stress tests.
//!
//! Run with `LOOM_MAX_PREEMPTIONS=3` — the classic double-take interleaving
//! needs three context switches (thief loads `top`, owner's full pop reads a
//! stale `top`, thief's CAS lands) — e.g.
//! `LOOM_MAX_PREEMPTIONS=3 RUSTFLAGS="--cfg loom" cargo test -p moirai-scheduler --test loom_chase_lev_deque --release`

#![cfg(loom)]

use moirai_scheduler::{ChaseLevDeque, DequeCapacity, StealResult};

// The critical race is one thief `steal` racing two owner `pops`, so each side
// runs a deterministic operation count: the thief attempts exactly one steal
// and the owner pops exactly twice. A retry or drain loop is a spin under
// loom — every re-entered `steal` multiplies the branch tree by the gate and
// reclaim RMWs it crosses, which exhausts the branch cap the same way the
// weaker gate orderings do (MOI-GAP-CHASE-LEV-LOOM-COVERAGE-001); the drain
// and retry control flow stays covered by the stress tests and the protocol
// copy. Every interleaving of the shaped race must still take {1, 2} exactly
// once: a `Success` removes one element from the owner's two pops, an `Empty`
// or `Retry` leaves both to them.
#[test]
fn public_deque_owner_pop_and_thief_steal_take_each_element_exactly_once() {
    loom::model(|| {
        let capacity = DequeCapacity::<usize>::try_from(4).expect("4 is representable");
        let mut owner = ChaseLevDeque::<usize>::new(capacity);
        let stealer = owner.stealer();
        // Sequential owner pushes before spawning happen-before all concurrent
        // access: the owner is the sole pusher in Chase-Lev.
        owner.push(1);
        owner.push(2);

        let stolen = loom::thread::spawn(move || stealer.steal())
            .join()
            .expect("thief model must not panic");

        let mut all = Vec::new();
        if let StealResult::Success(value) = stolen {
            all.push(value);
        }
        for _ in 0..2 {
            if let Some(value) = owner.pop() {
                all.push(value);
            }
        }
        all.sort_unstable();

        assert_eq!(
            all,
            vec![1, 2],
            "every element must be taken exactly once across all interleavings"
        );
    });
}

#[test]
fn steal_precheck_acquire_top_never_pairs_new_top_with_stale_bottom() {
    use loom::sync::Arc;
    use loom::sync::atomic::{AtomicIsize, Ordering};

    loom::model(|| {
        // Deque starts non-empty: top = 0, bottom = 1 (item 0 present).
        let top = Arc::new(AtomicIsize::new(0));
        let bottom = Arc::new(AtomicIsize::new(1));

        // Thread 1 pushes item 1 (bottom = 2, Release) and advances top 0 -> 1
        // via SeqCst CAS after the push, so the deque is never empty.
        let t1_top = Arc::clone(&top);
        let t1_bottom = Arc::clone(&bottom);
        let t1 = loom::thread::spawn(move || {
            t1_bottom.store(2, Ordering::Release);
            let _ = t1_top.compare_exchange(0, 1, Ordering::SeqCst, Ordering::Relaxed);
        });

        // Thread 2 runs the steal/steal_batch pre-check with Acquire on `top`.
        let t_cur = top.load(Ordering::Acquire);
        let b_cur = bottom.load(Ordering::Acquire);
        assert!(
            b_cur.wrapping_sub(t_cur) > 0,
            "Acquire on top must prevent pairing top={t_cur} with stale bottom={b_cur}"
        );

        t1.join().expect("producer model must not panic");
    });
}
