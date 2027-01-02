//! One-shot completion cell: one result, one waiter, one hand-off.
//!
//! `ResultCell` carries a producer's single output to a single consumer and
//! wakes the parked waiter across that hand-off. It is the completion path
//! shared by `moirai-core`'s blocking `TaskResultSlot` and `moirai-async`'s
//! `AsyncResultSlot`: both need this atomic hand-off, and neither may reintroduce
//! a lock or a per-task waker map on the result path.
//!
//! # Roles
//!
//! The cell is reached through an `Arc` shared by exactly two owners:
//!
//! - the **producer** finishes with [`complete`](ResultCell::complete) or
//!   [`close`](ResultCell::close). Only the first claim can publish;
//! - the **consumer** calls [`try_take_ready`](ResultCell::try_take_ready) and
//!   [`register`](ResultCell::register) from its own poll or park loop, and
//!   [`take_waiter`](ResultCell::take_waiter) when it abandons the result.
//!
//! Because those are the only two owners, the `result` and `waiter` cells need
//! no lock. The type does not enforce that, so the consumer's waiter operations
//! ([`register`](ResultCell::register), [`register_owned`](ResultCell::register_owned)
//! and [`take_waiter`](ResultCell::take_waiter)) are `unsafe` and their caller
//! vouches for the single consumer. The producer runs
//! once; the consumer is serialized with itself (`poll` takes `Pin<&mut Self>`
//! on the async side, and the blocking side registers once per wait); and `Drop`
//! runs only after the last `Arc`, so it has exclusive access and races neither
//! side.
//!
//! # State machine
//!
//! `state: AtomicU8` is the sole synchronization variable; the `result` and
//! `waiter` cells are touched only while a transition grants exclusive access to
//! them (C = consumer, P = producer):
//!
//! ```text
//!   PENDING --C claim--> UPDATING_WAITER --C publish--> WAITING
//!   PENDING --P complete--> WRITING
//!   WAITING --C replace--> UPDATING_WAITER
//!   WAITING --C remove--> UPDATING_WAITER --C publish--> PENDING
//!   WAITING --P complete--> WRITING
//!   WRITING --P publish--> READY --C take--> TAKEN
//!   WRITING --P close--> CLOSED (no initialized result)
//! ```
//!
//! `WRITING` is the producer's exclusive claim on `result`, and `READY`
//! publishes it after any parked waiter has moved into producer-local storage.
//! The wake can still be in progress. Keep the cell alive until every call
//! returns, even when readiness has been observed through an acquire.
//! `UPDATING_WAITER` is the consumer's exclusive claim on `waiter`
//! while it installs the first waiter or replaces a stale one, past which the
//! producer spins. Every first registration enters that state. A repeat enters it
//! only when [`Waiter::REPLACE_ON_REPEAT`] is set; otherwise registration returns
//! before cloning or claiming the cell. Removal enters it from `WAITING` only,
//! takes the waiter out and publishes `PENDING`, so a later registration or a
//! completion sees an empty, unclaimed cell. Removal never waits on the
//! producer: once completion has claimed `WAITING -> WRITING` the waiter is the
//! producer's to wake, and removal returns `None`.
//!
//! # Cell-access invariants (what the per-site `// SAFETY:` comments rely on)
//!
//! 1. **`result`: written once, read once.** Only the producer writes it, only
//!    under `WRITING` (entered by winning the producer transition, so no
//!    consumer can see it yet). It is read exactly once — by the unique
//!    `READY -> TAKEN` consumer transition, or by `Drop` at `READY` when the
//!    consumer never took it.
//! 2. **`waiter`: written by the consumer, read once by the producer.** The
//!    consumer clones before claiming the cell. A successful `PENDING` or
//!    `WAITING` transition to `UPDATING_WAITER` grants exclusive access to an
//!    `Option` that is respectively empty or initialized; one replace installs
//!    the clone. The consumer then releases `WAITING` before dropping the old
//!    waiter, so a reentrant or unwinding destructor sees a consistent published
//!    state. A failed claim leaves the shared option unchanged and drops only the
//!    uninstalled clone. The producer reads the option exactly once, on `WAITING
//!    -> WRITING`; the consumer may instead take it back on `WAITING ->
//!    UPDATING_WAITER -> PENDING`; otherwise `Drop` at `WAITING` drops it.
//!    Removal publishes `PENDING` before returning the waiter, so the caller
//!    destroys it outside the claim.
//! 3. **No lost wakeup.** [`complete`](ResultCell::complete) on the `PENDING ->
//!    WRITING` path (it beat registration) deliberately does not wake: no waiter
//!    is registered yet. Liveness therefore requires the consumer to check →
//!    [`register`](ResultCell::register) → **re-check**; should `complete` land in that
//!    window, the re-check observes `READY`. That re-check is load-bearing, not
//!    defensive — dropping it reintroduces a hang. For producers that can
//!    close, check for both a result and closure before and after registration.
//!
//! # Ordering
//!
//! Each cell access is ordered by a release/acquire pair on `state`: the writer
//! releases on the publishing transition, and the reader acquires on the
//! transition that reads the cell. The successful `WAITING -> UPDATING_WAITER`
//! claim acquires the current waiter before replacement. The single
//! `UPDATING_WAITER -> WAITING` release publishes both initial and replacement
//! waiters; `WAITING -> WRITING` acquires whichever was published before reading
//! it. Removal acquires the waiter on its `WAITING -> UPDATING_WAITER` claim and
//! releases the emptied cell with `UPDATING_WAITER -> PENDING`, which the next
//! registration's claim acquires. `READY -> TAKEN` likewise acquires `result`. The `PENDING -> WRITING`
//! success is `Relaxed`: that path reads neither cell before its own
//! `store(READY, Release)` publishes `result`, so it carries no incoming edge to
//! establish.
//!
//! # The waiter payload
//!
//! [`Waiter`] abstracts the parked handle: `thread::Thread` for the blocking
//! side, `Waker` for the async one. The two differ in exactly one behaviour, and
//! it is a trait constant rather than a branch —
//! [`REPLACE_ON_REPEAT`](Waiter::REPLACE_ON_REPEAT) is `false` for a thread,
//! which parks once per wait and must not be overwritten, and `true` for a
//! waker, which a re-poll may legitimately replace. Each instantiation therefore
//! compiles to its own machine, and both share this one copy of the protocol,
//! its invariants and its ordering argument.
//!
//! # Code size
//!
//! Only the result write and take touch `T`. Registration, removal and the
//! producer's claim and wake read only the state word and the waiter, so they
//! live in private functions generic over the waiter and state word alone. Each
//! `ResultCell<T, ..>` method that does not move a `T` is a thin forwarder, and a
//! crate with many result types compiles the waiter machine once per waiter
//! type instead of once per `T`.
//!
//! # Layout
//!
//! The cell is packed by default: the state word sits beside the two cells with
//! no padding, which is what a per-task allocation wants. A caller that wants the
//! state in an interference sector of its own supplies that as the
//! [`StateWord`] — `moirai-core`'s `TaskResultSlot` passes
//! `CacheAligned<AtomicU8>` — and the machine runs identically either way, since
//! the alignment never reaches the protocol.

use core::cell::UnsafeCell;
use core::mem::MaybeUninit;
use core::sync::atomic::{AtomicU8, Ordering};

mod state_word;

pub use state_word::StateWord;

const RESULT_PENDING: u8 = 0;
const RESULT_WAITING: u8 = 1;
const RESULT_UPDATING_WAITER: u8 = 2;
const RESULT_WRITING: u8 = 3;
const RESULT_READY: u8 = 4;
const RESULT_TAKEN: u8 = 5;
const RESULT_CLOSED: u8 = 6;

/// A handle that can be parked on and woken once.
///
/// See the [module docs](self#the-waiter-payload) for the one behaviour the two
/// implementations differ in.
pub trait Waiter: Send + Clone + Sized {
    /// Whether registering again while one is already parked replaces it.
    ///
    /// `false` for a thread handle: the blocking side registers once per wait, so
    /// a second registration is a no-op rather than an overwrite. `true` for a
    /// waker: a re-poll may carry a different waker and the newest must win.
    const REPLACE_ON_REPEAT: bool;

    /// Wake the parked waiter.
    fn wake(self);
}

/// A thread parks once per wait, so a repeat registration is a no-op.
#[cfg(feature = "std")]
impl Waiter for std::thread::Thread {
    const REPLACE_ON_REPEAT: bool = false;

    fn wake(self) {
        std::thread::Thread::unpark(&self);
    }
}

/// A waker may be replaced between polls, so the newest registration wins.
impl Waiter for core::task::Waker {
    const REPLACE_ON_REPEAT: bool = true;

    fn wake(self) {
        core::task::Waker::wake(self);
    }
}

/// Single-producer, single-consumer completion cell for one unit of work.
///
/// The state word's storage is a parameter ([`StateWord`]), so each caller keeps
/// the layout it needs; see [the layout note](self#layout).
pub struct ResultCell<T, W: Waiter, S: StateWord = AtomicU8> {
    result: UnsafeCell<MaybeUninit<T>>,
    state: S,
    waiter: UnsafeCell<Option<W>>,
}

// SAFETY: the cell has one producer and one consumer. Atomic states serialize
// result publication, result consumption, and waiter updates, so concurrent
// `&self` use is sound exactly when the payload and the waiter may each move
// between threads.
unsafe impl<T: Send, W: Waiter, S: StateWord> Send for ResultCell<T, W, S> {}

// SAFETY: shared access is mediated by the state machine; the result and waiter
// cells are touched only after the corresponding atomic transition succeeds.
unsafe impl<T: Send, W: Waiter, S: StateWord> Sync for ResultCell<T, W, S> {}

impl<T, W: Waiter, S: StateWord> ResultCell<T, W, S> {
    /// Create an empty cell.
    #[must_use]
    pub fn new() -> Self {
        Self {
            result: UnsafeCell::new(MaybeUninit::uninit()),
            state: S::pending(),
            waiter: UnsafeCell::new(None),
        }
    }

    /// Publish the result, waking the parked waiter if one is registered.
    ///
    /// Called exactly once by the producer; a second call is a no-op.
    pub fn complete(&self, result: T) {
        let Some(waiting) = begin_completion(&self.state) else {
            return;
        };

        // SAFETY: WRITING is reachable only after `begin_completion` wins the
        // producer transition, so no consumer can read this cell yet.
        unsafe {
            (*self.result.get()).write(result);
        }

        // Take the waiter while WRITING is still held, before publishing
        // RESULT_READY: once RESULT_READY is visible, the hand-off is complete
        // and `self.waiter` must already be empty so `complete` never touches
        // `self` again after the Release store.
        let waiter = if waiting {
            // SAFETY: `begin_completion` won `WAITING -> WRITING`, which
            // acquired the waiter published by registration and excludes the
            // consumer from the waiter cell while WRITING is held.
            Some(unsafe { take_claimed_waiter(&self.waiter) })
        } else {
            None
        };

        self.state.store(RESULT_READY, Ordering::Release);

        if let Some(waiter) = waiter {
            waiter.wake();
        }
    }

    /// Close the cell without publishing a value, waking any parked waiter.
    ///
    /// Used when the producer terminates without producing a `T` (e.g., task
    /// panic or executor teardown) so a waiting consumer unblocks immediately
    /// instead of hanging forever. If a result was already published (or the
    /// cell was already closed), this is a no-op.
    pub fn close(&self) {
        let Some(waiting) = begin_completion(&self.state) else {
            return;
        };

        let waiter = if waiting {
            // SAFETY: WAITING -> WRITING acquired the registered waiter.
            // The producer still holds WRITING and has no result to publish.
            Some(unsafe { take_claimed_waiter(&self.waiter) })
        } else {
            None
        };

        self.state.store(RESULT_CLOSED, Ordering::Release);

        if let Some(waiter) = waiter {
            waiter.wake();
        }
    }

    /// Whether the producer closed the cell without publishing a value.
    #[must_use]
    pub fn is_closed(&self) -> bool {
        self.state.load(Ordering::Acquire) == RESULT_CLOSED
    }

    /// Take the result if the producer has published it.
    pub fn try_take_ready(&self) -> Option<T> {
        if self
            .state
            .compare_exchange(
                RESULT_READY,
                RESULT_TAKEN,
                Ordering::Acquire,
                Ordering::Relaxed,
            )
            .is_ok()
        {
            // SAFETY: READY is published only after the producer initializes the
            // result cell; READY -> TAKEN is a unique consumer transition.
            Some(unsafe { (*self.result.get()).assume_init_read() })
        } else {
            None
        }
    }

    /// Take the result only if a relaxed load already observed it, for a spin
    /// loop that re-checks: the load is the hint, [`try_take_ready`](ResultCell::try_take_ready)
    /// is the decision.
    pub fn try_take_observed_ready(&self) -> Option<T> {
        if self.state.load(Ordering::Relaxed) == RESULT_READY {
            self.try_take_ready()
        } else {
            None
        }
    }

    /// Whether the producer has closed or published a result, even if taken.
    ///
    /// Consumption transfers the result but does not undo its completion.
    #[must_use]
    pub fn is_completed(&self) -> bool {
        matches!(
            self.state.load(Ordering::Acquire),
            RESULT_READY | RESULT_TAKEN | RESULT_CLOSED
        )
    }

    /// Whether a waiter is parked and no result has been published yet.
    ///
    /// The complement of [`is_completed`](ResultCell::is_completed) would also
    /// answer true before any registration, so this reports the waiting state
    /// itself: it is what distinguishes a registration that took effect from
    /// one that never ran.
    #[must_use]
    pub fn has_registered_waiter(&self) -> bool {
        self.state.load(Ordering::Acquire) == RESULT_WAITING
    }

    /// Park a clone of `waiter`, or replace the parked one when
    /// [`REPLACE_ON_REPEAT`](Waiter::REPLACE_ON_REPEAT) is set.
    ///
    /// Registration retries until the state is settled. It clones once, before
    /// claiming the waiter cell, installs through one [`Option::replace`], and
    /// publishes `WAITING` before dropping a replaced waiter. A failed claim
    /// retries with the same uninstalled clone, and unwinding from cloning or
    /// replacement destruction leaves the published state consistent. The
    /// caller must also check [`is_closed`](Self::is_closed) if closure is possible,
    /// and must re-check [`try_take_ready`](ResultCell::try_take_ready) after this
    /// returns: a `complete` that raced in before the registration does not wake,
    /// because it saw no waiter. See the
    /// [module docs](self#cell-access-invariants).
    ///
    /// # Safety
    ///
    /// The waiter cell has one writer at a time, so no other consumer waiter
    /// operation (`register`, [`register_owned`](ResultCell::register_owned) or
    /// [`take_waiter`](ResultCell::take_waiter)) may run on this cell concurrently, and `waiter.clone()` must not reach
    /// back into this cell. The cell has one consumer by construction (a blocking
    /// join takes the handle by value; an async poll takes `Pin<&mut Self>`), and
    /// the caller is that consumer.
    pub unsafe fn register(&self, waiter: &W) {
        // SAFETY: forwarded from this method's contract.
        unsafe { register_waiter(&self.state, &self.waiter, waiter) };
    }

    /// Park `waiter` itself, or replace the parked one when
    /// [`REPLACE_ON_REPEAT`](Waiter::REPLACE_ON_REPEAT) is set.
    ///
    /// The by-value form of [`register`](ResultCell::register), for a caller
    /// that already built a fresh waiter (for example by wrapping a cloned
    /// `Waker`): the cell installs that value instead of cloning it again. The
    /// protocol is otherwise identical; when registration does not install the
    /// waiter (a result is already published, or a non-replacing waiter is
    /// already parked) `waiter` is dropped before this returns. The same
    /// re-check after registration is required.
    ///
    /// # Safety
    ///
    /// The same contract as [`register`](ResultCell::register): no other
    /// consumer waiter operation may run on this cell concurrently.
    ///
    /// # Examples
    ///
    /// ```
    /// use core::task::Waker;
    /// use moirai_utils::ResultCell;
    ///
    /// let cell = ResultCell::<usize, Waker>::new();
    /// // SAFETY: this scope is the cell's only consumer.
    /// unsafe { cell.register_owned(Waker::noop().clone()) };
    /// assert!(cell.has_registered_waiter());
    /// ```
    pub unsafe fn register_owned(&self, waiter: W) {
        // SAFETY: forwarded from this method's contract.
        unsafe { install_waiter(&self.state, &self.waiter, waiter) };
    }

    /// Remove and return the parked waiter without waking it.
    ///
    /// The consumer calls this when it abandons the result (a dropped handle),
    /// so the cell stops retaining a waiter nobody will poll and completion
    /// does not wake it. Removal makes no claim on the result: a later
    /// [`complete`](ResultCell::complete) still publishes, and a later
    /// registration still works.
    ///
    /// Returns `None` when no waiter is parked, or when completion already
    /// claimed it; the producer then wakes it as usual. The cell is back to
    /// `PENDING` (or past it) before this returns, so destroying the returned
    /// waiter may re-enter this cell.
    ///
    /// # Safety
    ///
    /// No other consumer waiter operation ([`register`](ResultCell::register),
    /// [`register_owned`](ResultCell::register_owned) or `take_waiter`) may run
    /// on this cell concurrently.
    ///
    /// # Examples
    ///
    /// ```
    /// use core::task::Waker;
    /// use moirai_utils::ResultCell;
    ///
    /// let cell = ResultCell::<usize, Waker>::new();
    /// // SAFETY: this scope is the cell's only consumer.
    /// unsafe { cell.register(Waker::noop()) };
    /// // SAFETY: registration returned and this scope is still the only consumer.
    /// let waiter = unsafe { cell.take_waiter() };
    /// assert!(waiter.is_some());
    /// assert!(!cell.has_registered_waiter());
    /// cell.complete(7);
    /// assert_eq!(cell.try_take_ready(), Some(7));
    /// ```
    #[must_use = "the removed waiter is returned so the caller drops it outside the claim"]
    pub unsafe fn take_waiter(&self) -> Option<W> {
        // SAFETY: forwarded from this method's contract.
        unsafe { remove_waiter(&self.state, &self.waiter) }
    }
}

// ── Waiter machine (independent of `T`) ──────────────────────────────────────
//
// These functions read and write only the state word and the waiter cell, so
// they are generic over `W` and `S` alone. Keeping them out of the
// `ResultCell<T, W, S>` impl means each result type does not instantiate its
// own copy; see the module's code-size note.

/// Register a clone of `waiter`, skipping the clone when registration would
/// return without installing.
///
/// # Safety
///
/// The caller is the cell's only consumer, as [`ResultCell::register`] states.
unsafe fn register_waiter<W: Waiter, S: StateWord>(
    state: &S,
    slot: &UnsafeCell<Option<W>>,
    waiter: &W,
) {
    loop {
        match state.load(Ordering::Acquire) {
            RESULT_PENDING => break,
            RESULT_WAITING if W::REPLACE_ON_REPEAT => break,
            RESULT_UPDATING_WAITER | RESULT_WRITING => core::hint::spin_loop(),
            _ => return,
        }
    }
    // Cloning may unwind, so the published state and waiter remain untouched
    // until the replacement exists and the install claims the waiter cell.
    // SAFETY: forwarded from this function's contract.
    unsafe { install_waiter(state, slot, waiter.clone()) };
}

/// Install `replacement` as the parked waiter.
///
/// # Safety
///
/// The caller is the cell's only consumer, as [`ResultCell::register`] states.
unsafe fn install_waiter<W: Waiter, S: StateWord>(
    state: &S,
    slot: &UnsafeCell<Option<W>>,
    replacement: W,
) {
    loop {
        let observed = match state.load(Ordering::Acquire) {
            RESULT_PENDING => RESULT_PENDING,
            RESULT_WAITING if W::REPLACE_ON_REPEAT => RESULT_WAITING,
            RESULT_UPDATING_WAITER | RESULT_WRITING => {
                core::hint::spin_loop();
                continue;
            }
            // A parked non-replacing waiter stays; a published result needs no
            // waiter. Either way `replacement` was never installed.
            _ => return,
        };

        if state
            .compare_exchange(
                observed,
                RESULT_UPDATING_WAITER,
                Ordering::Acquire,
                Ordering::Acquire,
            )
            .is_err()
        {
            continue;
        }

        // SAFETY: UPDATING_WAITER excludes the producer. PENDING owns None;
        // WAITING owns Some, so one replace installs both first and repeated
        // registrations without exposing a partially updated slot.
        let replaced = unsafe { (*slot.get()).replace(replacement) };
        debug_assert_eq!(replaced.is_some(), observed == RESULT_WAITING);
        state.store(RESULT_WAITING, Ordering::Release);
        // A waiter destructor may re-enter completion or unwind. Both require
        // the replacement and WAITING state to be published first.
        drop(replaced);
        return;
    }
}

/// Take the parked waiter back without waking it.
///
/// # Safety
///
/// The caller is the cell's only consumer, as [`ResultCell::take_waiter`] states.
unsafe fn remove_waiter<W: Waiter, S: StateWord>(
    state: &S,
    slot: &UnsafeCell<Option<W>>,
) -> Option<W> {
    loop {
        match state.load(Ordering::Acquire) {
            RESULT_WAITING => {}
            // Only this consumer enters UPDATING_WAITER, and its operations are
            // serialized, so this arm is unreachable under the contract; spin
            // like registration does rather than read a claimed cell.
            RESULT_UPDATING_WAITER => {
                core::hint::spin_loop();
                continue;
            }
            // PENDING holds no waiter. WRITING after WAITING means the producer
            // owns the waiter. Terminal states never retain a waiter, even
            // if the producer has yet to invoke the wake.
            _ => return None,
        }
        if state
            .compare_exchange(
                RESULT_WAITING,
                RESULT_UPDATING_WAITER,
                Ordering::Acquire,
                Ordering::Acquire,
            )
            .is_err()
        {
            // The producer claimed WAITING -> WRITING first; re-classify.
            continue;
        }
        // SAFETY: WAITING -> UPDATING_WAITER acquired the published waiter and
        // excludes the producer, which spins until the claim is released.
        let removed = unsafe { (*slot.get()).take() };
        debug_assert!(removed.is_some(), "WAITING owns an initialized waiter");
        // The emptied cell is published before the caller destroys `removed`,
        // whose destructor may re-enter completion or registration.
        state.store(RESULT_PENDING, Ordering::Release);
        return removed;
    }
}

/// Take the waiter the producer claimed with `WAITING -> WRITING`.
///
/// # Safety
///
/// The caller won `WAITING -> WRITING` on this cell's state word and has not
/// yet published `RESULT_READY` or `RESULT_CLOSED`.
unsafe fn take_claimed_waiter<W: Waiter>(slot: &UnsafeCell<Option<W>>) -> W {
    // SAFETY: forwarded from this function's contract: the claim acquired the
    // registration's release of the waiter and excludes the consumer.
    unsafe { (*slot.get()).take() }.expect("invariant: WAITING state owns an initialized waiter")
}

/// Claim the producer side of the hand-off.
///
/// Returns `Some(waiting)` with the result cell claimed for writing, or `None`
/// when the result was already published (or taken) and the caller must abandon
/// its value.
fn begin_completion<S: StateWord>(state: &S) -> Option<bool> {
    loop {
        match state.load(Ordering::Acquire) {
            RESULT_PENDING => {
                if state
                    .compare_exchange(
                        RESULT_PENDING,
                        RESULT_WRITING,
                        Ordering::Relaxed,
                        Ordering::Acquire,
                    )
                    .is_ok()
                {
                    return Some(false);
                }
            }
            RESULT_WAITING => {
                if state
                    .compare_exchange(
                        RESULT_WAITING,
                        RESULT_WRITING,
                        Ordering::Acquire,
                        Ordering::Acquire,
                    )
                    .is_ok()
                {
                    return Some(true);
                }
            }
            RESULT_UPDATING_WAITER => core::hint::spin_loop(),
            _ => return None,
        }
    }
}

impl<T, W: Waiter, S: StateWord> Default for ResultCell<T, W, S> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T, W: Waiter, S: StateWord> Drop for ResultCell<T, W, S> {
    fn drop(&mut self) {
        // Drop has exclusive ownership after safe ownership hand-off. Arc's
        // final release/acquire edge makes prior owner writes visible; this
        // relaxed load only classifies initialized storage and does not acquire
        // a result for concurrent consumption.
        match self.state.load(Ordering::Relaxed) {
            RESULT_READY => {
                // SAFETY: READY means the result cell is initialized and no
                // consumer took it, because drop has exclusive access.
                unsafe {
                    self.result.get_mut().assume_init_drop();
                }
            }
            RESULT_WAITING => {
                // WAITING means the option owns one waiter; dropping has
                // exclusive access, so taking it performs ordinary owned-value
                // destruction without consulting uninitialized storage.
                drop(self.waiter.get_mut().take());
            }
            _ => {}
        }
    }
}

#[cfg(all(test, feature = "std"))]
mod tests;
