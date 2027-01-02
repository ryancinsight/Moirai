//! Shared state of a Chase-Lev deque: indices, storage pointer, and lifecycle.

mod resize;

use super::super::reclaim::{DeferredReclaim, DequeReclaimPolicy, DequeReclaimState};
use super::capacity::DequeCapacity;
use super::{
    gate::{ResizeGate, StealAccessGuard},
    storage::{Array, Generation},
};
use crate::deque::loom_interop::atomic::{AtomicIsize, AtomicPtr, Ordering};
use moirai_core::CacheAligned;
use std::{cell::RefCell, marker::PhantomData, panic::AssertUnwindSafe};

// Compile-time guarantee of the false-sharing fix: wrapping `bottom`/`top` in
// `CacheAligned` forces the whole deque to ≥64-byte alignment, so two deques in
// a priority array (`[ChaseLevDeque<_>; N]`) can never share a cache line.
// Alignment is independent of `T`, so `u8` is a representative witness.
const _: () = assert!(core::mem::align_of::<ChaseLevInner<u8, DeferredReclaim>>() >= 64);

pub(crate) struct ChaseLevInner<T, P>
where
    P: DequeReclaimPolicy,
{
    // `bottom` is written only by the owning worker (push/pop); `top` is
    // CAS'd by thieves (steal). Co-locating them on one cache line makes every
    // steal invalidate the owner's `bottom` line and vice versa, so each is
    // isolated to its own 64-byte line. This also forces the whole struct to
    // 64-byte alignment, eliminating false sharing between adjacent deques in
    // the per-worker priority array (`[ChaseLevDeque<_>; PRIORITY_LEVELS]`).
    pub(crate) bottom: CacheAligned<AtomicIsize>,
    pub(crate) top: CacheAligned<AtomicIsize>,
    pub(super) array: AtomicPtr<Array<T>>,
    // Only this cell needs an unwind-safety proof. Allocation and copying
    // precede the handoff. Between linking the old head and publishing the
    // new pointer there is no user code, allocation or fallible operation.
    // Reclamation detaches before dropping. Unwinding releases the borrow
    // before opening the gate and leaves a complete published generation.
    generations: AssertUnwindSafe<RefCell<Generation<T>>>,
    resize_gate: ResizeGate,
    pub(crate) reclaim: P::State,
    policy: PhantomData<P>,
}

impl<T, P> ChaseLevInner<T, P>
where
    P: DequeReclaimPolicy,
{
    /// Only the non-cloneable, non-Sync owner changes generations. Thieves
    /// never touch the cell. The gate drains readers before the borrow, and
    /// the borrow ends before the gate reopens, including during unwinding.
    fn with_generation<R>(&self, operation: impl FnOnce(&mut Generation<T>) -> R) -> R {
        let _claim = self.resize_gate.claim(|| {});
        let mut head = self.generations.borrow_mut();
        operation(&mut head)
    }

    pub(super) fn enter_steal_access(&self) -> StealAccessGuard<'_> {
        self.resize_gate.enter(|| {}, || {})
    }

    pub(super) fn new(capacity: DequeCapacity<T>) -> Self {
        let capacity = capacity.get();
        let generation = Generation::new(capacity, 0);

        Self {
            bottom: CacheAligned::new(AtomicIsize::new(0)),
            top: CacheAligned::new(AtomicIsize::new(0)),
            array: AtomicPtr::new(std::ptr::from_ref(generation.array()).cast_mut()),
            generations: AssertUnwindSafe(RefCell::new(generation)),
            resize_gate: ResizeGate::new(),
            reclaim: P::State::default(),
            policy: PhantomData,
        }
    }

    pub(super) fn len(&self) -> usize {
        let b = self.bottom.load(Ordering::Relaxed);
        let t = self.top.load(Ordering::Relaxed);
        b.wrapping_sub(t).max(0) as usize
    }

    /// Slot count of the currently published array.
    pub(super) fn capacity(&self) -> usize {
        // A stealer reads this from any thread. Entering the resize gate and the
        // reclaim guard, as a steal does, keeps the array it loads from being
        // retired and then freed by `try_reclaim_shared` before the read.
        let _access = self.enter_steal_access();
        let _guard = self.reclaim.enter();
        // SAFETY: `array` always points at a live `Array<T>` published by the
        // owner. The gate excludes a concurrent resize and the guard excludes a
        // concurrent reclaim, so the loaded array is neither retired nor freed
        // until this read ends.
        unsafe { &*self.array.load(Ordering::Acquire) }.capacity()
    }

    pub(super) fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl<T, P> Drop for ChaseLevInner<T, P>
where
    P: DequeReclaimPolicy,
{
    fn drop(&mut self) {
        // Exclusive `&mut self` in drop means no concurrent access can exist,
        // so a `Relaxed` load reads the final value on both the std and loom
        // atomic backends (loom's atomics expose no `get_mut`).
        let top = self.top.0.load(Ordering::Relaxed);
        let bottom = self.bottom.0.load(Ordering::Relaxed);
        let head = self.generations.get_mut();
        let len = bottom.wrapping_sub(top);
        for i in 0..len {
            // SAFETY: exclusive access to the current ring and exactly the
            // live indices. The generation chain only releases backing storage.
            unsafe { drop(head.array().read(top.wrapping_add(i))) };
        }
    }
}

// SAFETY: deque endpoints transfer `T` by ownership (owner push/pop,
// stealer take), so values never yield cross-thread references.
unsafe impl<T, P> Send for ChaseLevInner<T, P>
where
    T: Send,
    P: DequeReclaimPolicy,
    P::State: Send,
{
}

// SAFETY: the generations RefCell is private and accessed only under the
// exclusive resize claim by the single owner, or during exclusive Drop.
// Thieves read only the atomic pointer and never the cell or its borrow flag.
// All shared access is arbitrated by the top/bottom index protocol
// and the reclamation policy's epoch accounting; slot contents are touched
// only by the thread that won the claiming CAS.
unsafe impl<T, P> Sync for ChaseLevInner<T, P>
where
    T: Send,
    P: DequeReclaimPolicy,
    P::State: Sync,
{
}

#[cfg(test)]
impl<T, P: DequeReclaimPolicy> super::endpoints::ChaseLevDeque<T, P> {
    pub(crate) fn retired_array_count(&self) -> usize {
        self.inner.with_generation(|head| head.retired_count())
    }
}

#[cfg(test)]
mod tests {
    use crate::{ChaseLevDeque, DequeCapacity};
    use std::panic::{AssertUnwindSafe, catch_unwind};

    #[test]
    fn chase_lev_deque_recovers_after_generation_claim_unwinds() {
        let _trace = tracing::subscriber::set_default(
            tracing_subscriber::fmt()
                .without_time()
                .with_test_writer()
                .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
                .finish(),
        );
        let mut deque = tracing::info_span!("arrange").in_scope(|| {
            let mut deque = ChaseLevDeque::<usize>::new(DequeCapacity::minimum());
            for item in 0..40 {
                deque.push(item);
            }
            deque
        });
        tracing::info_span!("act").in_scope(|| {
            let unwind = catch_unwind(AssertUnwindSafe(|| {
                deque
                    .inner
                    .with_generation(|_| panic!("generation update interrupted"));
            }));
            assert_eq!(
                unwind
                    .expect_err("claimed operation must unwind")
                    .downcast_ref::<&str>(),
                Some(&"generation update interrupted")
            );

            // A rejected nested claim must never drop the outer guard.
            deque.inner.with_generation(|_| {
                let claimed = deque.inner.resize_gate.state();
                assert_ne!(claimed, 0);
                let nested = catch_unwind(AssertUnwindSafe(|| deque.inner.with_generation(|_| ())));
                assert!(nested.is_err());
                assert_eq!(deque.inner.resize_gate.state(), claimed);
            });
            for item in 40..80 {
                deque.push(item);
            }
        });
        tracing::info_span!("assert").in_scope(|| {
            assert_eq!(deque.inner.resize_gate.state(), 0);
            assert_eq!(deque.retired_array_count(), 3);
            for item in (0..80).rev() {
                assert_eq!(deque.pop(), Some(item));
            }
            assert_eq!(deque.pop(), None);
        });
    }
}
