//! Buffer replacement under the resize gate: growth, shrink, and reclamation.

use super::{ChaseLevInner, DequeCapacity, Generation};
use crate::deque::loom_interop::atomic::Ordering;
use crate::deque::reclaim::{DequeReclaimPolicy, DequeReclaimState, SharedEpochReclaim};

impl<T, P> ChaseLevInner<T, P>
where
    P: DequeReclaimPolicy,
{
    pub(in crate::deque::chase_lev) fn resize(&self) {
        self.with_generation(|head| {
            let old_array = head.array();
            // Growth has no rejection channel. Once doubling can no longer form a
            // valid allocation layout, follow the allocator's unrecoverable
            // resource-exhaustion policy instead of panicking through safe `push`.
            let new_capacity = old_array
                .capacity()
                .checked_mul(2)
                .and_then(|capacity| DequeCapacity::<T>::try_from(capacity).ok())
                .unwrap_or_else(|| std::process::abort())
                .get();

            let b = self.bottom.load(Ordering::Relaxed);
            let t = self.top.load(Ordering::Relaxed);
            // SAFETY: the owner holds the resize gate and doubling leaves
            // space for the complete live interval. Retain the previous ring.
            unsafe { self.replace_ring(head, new_capacity, t, b) };
        });
    }

    /// Requires the sole owner, a closed and drained resize gate, and
    /// enough room for the live interval [top, bottom) in wrapping order.
    unsafe fn replace_ring(
        &self,
        head: &mut Generation<T>,
        capacity: usize,
        top: isize,
        bottom: isize,
    ) {
        let next = Generation::new(capacity, bottom);
        for offset in 0..bottom.wrapping_sub(top) {
            // SAFETY: every source index is live. The target is private and
            // distinct, and the interval is shorter than both capacities.
            unsafe {
                head.array()
                    .copy_slot_to(next.array(), top.wrapping_add(offset))
            };
        }
        head.replace(next);
        self.array.store(
            std::ptr::from_ref(head.array()).cast_mut(),
            Ordering::Release,
        );
    }

    /// Replaces a grown buffer with one of `capacity` slots once the deque is
    /// small enough to fit, freeing the old buffer and every retired one.
    ///
    /// Owner-only, reached through the `&mut` owner endpoint, so no `push` or
    /// `pop` runs concurrently. Claiming the resize gate drains every thief:
    /// each steal and each `capacity` read holds an admission for the whole
    /// span in which it can load the array pointer or a retired buffer, so once
    /// the claim is held no thread other than the owner can reach any buffer,
    /// and the old ones are freed here rather than retired. A thief admitted
    /// after the claim drops loads the replacement. The gate protocol is the
    /// one `tests/loom_chase_lev_resize_gate.rs` model-checks for `resize`.
    ///
    /// Returns whether storage was replaced. The deque keeps one slot of
    /// headroom beyond its live length (`push` grows at `capacity - 1`), so the
    /// replacement never grows again on the next push.
    pub(in crate::deque::chase_lev) fn shrink_to(&self, capacity: DequeCapacity<T>) -> bool {
        let target = capacity.get();
        // SAFETY: only the owner replaces the array and the caller is the
        // owner, so the pointer is live and stable until this call replaces it.
        if unsafe { &*self.array.load(Ordering::Relaxed) }.capacity() <= target {
            return false;
        }

        self.with_generation(|head| {
            let b = self.bottom.load(Ordering::Relaxed);
            let t = self.top.load(Ordering::Relaxed);
            let len = b.wrapping_sub(t);
            let fits = usize::try_from(len).is_ok_and(|len| len < target - 1);
            if !fits {
                return false;
            }

            // SAFETY: the fit check bounds the live interval. The exclusive
            // owner and claimed gate exclude every reader through reclamation.
            unsafe {
                self.replace_ring(head, target, t, b);
                head.reclaim();
            }
            true
        })
    }
}

impl<T> ChaseLevInner<T, SharedEpochReclaim> {
    pub(in crate::deque::chase_lev) fn try_reclaim_shared(&self) -> bool {
        if !self.reclaim.can_reclaim_shared() {
            return false;
        }

        // Closing the same gate used by resize prevents a thief from entering
        // after the zero-access observation and then loading a retired pointer.
        // Once the claim is held, the repeated reclaim-state check below covers
        // owner-side guards while this gate covers every thief-side guard.
        self.with_generation(|head| {
            if self.reclaim.active_accesses() != 0 {
                return false;
            }
            // SAFETY: the gate excludes thieves and the repeated epoch check
            // excludes outstanding owner accesses. The current ring stays live.
            unsafe { head.reclaim() }
        })
    }
}
