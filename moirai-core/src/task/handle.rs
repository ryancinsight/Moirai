#[cfg(feature = "std")]
use crate::error::TaskError;

use super::id_and_context::TaskId;

// ── std-only block ────────────────────────────────────────────────────────────

#[cfg(feature = "std")]
use core::mem::ManuallyDrop;
#[cfg(feature = "std")]
use core::pin::Pin;
#[cfg(feature = "std")]
use core::task::{Context, Poll, Waker};

#[cfg(feature = "std")]
use std::sync::{Arc, atomic::AtomicU8};
#[cfg(feature = "std")]
use std::thread;

#[cfg(feature = "std")]
use moirai_utils::{CacheAligned, ResultCell, Waiter};

// ── ResultWaitPolicy sealed module ────────────────────────────────────────────

#[cfg(feature = "std")]
pub(super) mod result_wait {
    pub(super) mod sealed {
        pub trait Sealed {}
    }

    /// Compile-time wait policy for task result handoff.
    ///
    /// Implementors are zero-sized marker types. `TaskResultSlot` receives the
    /// policy as a generic parameter, so the spin budget is const-folded and no
    /// runtime policy value is stored in the handle or slot.
    pub trait ResultWaitPolicy: sealed::Sealed {
        /// Maximum number of spin-loop iterations before parking the thread.
        const SPIN_ATTEMPTS: usize;
    }

    /// Zero-sized blocking wait policy: spins up to `MAX_SPIN_ATTEMPTS` then parks.
    #[derive(Debug, Clone, Copy, Default)]
    pub struct BlockingResultWait;

    impl sealed::Sealed for BlockingResultWait {}

    impl ResultWaitPolicy for BlockingResultWait {
        const SPIN_ATTEMPTS: usize = super::super::MAX_SPIN_ATTEMPTS;
    }
}

#[cfg(feature = "std")]
pub use result_wait::{BlockingResultWait, ResultWaitPolicy};

// ── TaskResultSlot (private) ──────────────────────────────────────────────────

/// One-shot cell carrying the result of a single scheduled task.
///
/// # Cache-line layout
///
/// The `state` field is the synchronisation point between the *producer*
/// (the worker that executes the task and writes the result) and the
/// *consumer* (the thread that called `JoinHandle::wait`).  Keeping
/// `state` on its own sector prevents false sharing: the producer
/// invalidates only that sector when storing `RESULT_READY`, and the
/// consumer accesses `result`/`waiter` beyond it.
///
/// [`CacheAligned`] supplies both halves of that layout — it aligns the slot
/// (and therefore the cell's `state` word) to
/// `moirai_utils::DESTRUCTIVE_INTERFERENCE_SIZE`, and its own size pushes
/// `result`/`waiter` past that boundary. The separation is 128 bytes on
/// x86-64/aarch64, where the adjacent-line prefetcher makes 64 too narrow;
/// the per-target value lives in `moirai-utils`, not in a literal here.
#[cfg(feature = "std")]
struct TaskResultSlot<T> {
    cell: ResultCell<Result<T, TaskError>, TaskWaiter, CacheAligned<AtomicU8>>,
}

#[cfg(feature = "std")]
#[derive(Clone)]
enum TaskWaiter {
    Thread(thread::Thread),
    Waker(Waker),
}

#[cfg(feature = "std")]
impl Waiter for TaskWaiter {
    const REPLACE_ON_REPEAT: bool = true;

    fn wake(self) {
        match self {
            Self::Thread(thread) => thread.unpark(),
            Self::Waker(waker) => waker.wake(),
        }
    }
}

/// The consumer side of the completion path.
///
/// The protocol — the state machine, its cell-access invariants and its ordering
/// argument — lives with [`ResultCell`] in `moirai-utils`. This type adds the
/// cache-aligned state word, switches between a parked [`thread::Thread`] and a
/// [`Waker`], and keeps the per-`T` take around the value-free spin-then-park
/// wait below.
#[cfg(feature = "std")]
impl<T> TaskResultSlot<T> {
    fn new() -> Self {
        Self {
            cell: ResultCell::new(),
        }
    }

    fn complete(&self, result: Result<T, TaskError>) {
        self.cell.complete(result);
    }

    /// Block until the task completes, then take the result.
    ///
    /// Returns `None` only when this consumer already took the result (a
    /// borrowed await); only the consumer moves `READY` to `TAKEN`, so a
    /// completed slot either hands the result over here or was taken earlier.
    /// The spin-then-park wait runs in [`block_until_completed`], monomorphized
    /// for direct inline atomic loads with an out-of-line cold park slow path;
    /// this method keeps only the take.
    ///
    /// # Safety
    ///
    /// The caller is the slot's only consumer: no other thread waits on, polls, or
    /// takes from this slot while this call runs.
    unsafe fn wait<P>(&self) -> Option<Result<T, TaskError>>
    where
        P: ResultWaitPolicy,
    {
        // SAFETY: forwarded from this method's contract.
        unsafe { block_until_completed::<P, _>(&self.cell) };
        self.try_take_ready()
    }

    fn is_completed(&self) -> bool {
        self.cell.is_completed()
    }

    fn try_take_ready(&self) -> Option<Result<T, TaskError>> {
        self.cell.try_take_ready()
    }

    /// # Safety
    ///
    /// The caller is the slot's only consumer.
    #[cfg(feature = "result-diagnostics")]
    unsafe fn register_waiter(&self) {
        // SAFETY: forwarded from this method's contract.
        unsafe { register_current_thread(&self.cell) };
    }

    /// # Safety
    ///
    /// The caller is the slot's only consumer.
    unsafe fn take_waiter(&self) -> Option<TaskWaiter> {
        // SAFETY: forwarded from this method's contract.
        unsafe { self.cell.take_waiter() }
    }

    #[cfg(feature = "result-diagnostics")]
    fn has_registered_waiter(&self) -> bool {
        self.cell.has_registered_waiter()
    }
}

// ── Monomorphized blocking wait ──────────────────────────────────────────────
//
// `block_until_completed` and the waiter-registration helpers are generic over
// `C: CompletionWait` so the hot spin loop compiles to direct inline atomic
// loads with zero vtable indirection per iteration, while the cold parking path
// stays out of line.

/// The value-free view of a blocking result cell.
#[cfg(feature = "std")]
trait CompletionWait {
    /// Whether the producer has published (or the consumer has taken) a result.
    fn is_completed(&self) -> bool;

    /// Install `waiter` as the parked waiter.
    ///
    /// # Safety
    ///
    /// The caller is the cell's only consumer.
    unsafe fn register_owned(&self, waiter: TaskWaiter);
}

#[cfg(feature = "std")]
impl<T> CompletionWait for ResultCell<Result<T, TaskError>, TaskWaiter, CacheAligned<AtomicU8>> {
    #[inline]
    fn is_completed(&self) -> bool {
        ResultCell::is_completed(self)
    }

    #[inline]
    unsafe fn register_owned(&self, waiter: TaskWaiter) {
        // SAFETY: forwarded from this method's contract.
        unsafe { ResultCell::register_owned(self, waiter) };
    }
}

/// Park the current thread on `cell`.
///
/// # Safety
///
/// The caller is the cell's only consumer.
#[cfg(feature = "std")]
#[inline]
unsafe fn register_current_thread<C: CompletionWait>(cell: &C) {
    // SAFETY: forwarded from this function's contract.
    unsafe { cell.register_owned(TaskWaiter::Thread(thread::current())) };
}

/// Install a fresh clone of `waker` on `cell`.
///
/// The clone is installed as-is rather than cloned a second time by
/// `ResultCell::register`.
///
/// # Safety
///
/// The caller is the cell's only consumer.
#[cfg(feature = "std")]
#[inline]
unsafe fn register_waker<C: CompletionWait>(cell: &C, waker: &Waker) {
    // SAFETY: forwarded from this function's contract.
    unsafe { cell.register_owned(TaskWaiter::Waker(waker.clone())) };
}

/// Cold slow path: register the current thread and park until `cell` completes.
///
/// # Safety
///
/// The caller is the cell's only consumer.
#[cfg(feature = "std")]
#[cold]
#[inline(never)]
unsafe fn park_until_completed<C: CompletionWait>(cell: &C) {
    // SAFETY: forwarded from this function's contract.
    unsafe { register_current_thread(cell) };

    while !cell.is_completed() {
        thread::park();
    }
}

/// Spin up to `P::SPIN_ATTEMPTS`, then register this thread and park until the
/// cell is completed.
///
/// The completion check is the `Acquire` load of the state word, so a return
/// observes the published result; the caller's take is then a single
/// `READY -> TAKEN` transition. The re-check after registration is
/// load-bearing: a completion that raced in before the registration saw no
/// waiter and did not unpark. See `ResultCell`.
///
/// # Safety
///
/// The caller is the cell's only consumer.
#[cfg(feature = "std")]
#[inline]
unsafe fn block_until_completed<P: ResultWaitPolicy, C: CompletionWait>(cell: &C) {
    if cell.is_completed() {
        return;
    }

    for _ in 0..P::SPIN_ATTEMPTS {
        if cell.is_completed() {
            return;
        }
        core::hint::spin_loop();
    }

    // SAFETY: forwarded from this function's contract.
    unsafe { park_until_completed(cell) };
}

// ── Diagnostic helpers (feature = "result-diagnostics") ──────────────────────

#[cfg(all(feature = "std", feature = "result-diagnostics"))]
const DIAGNOSTIC_READY_VALUE: usize = 42;

/// Diagnostic-only ready result-slot take path for benchmark attribution.
///
/// This and the other `diagnostic_result_slot_*` probes exist only with the
/// `result-diagnostics` feature, which is unstable: not covered by semver and
/// open to change in any release.
#[cfg(all(feature = "std", feature = "result-diagnostics"))]
pub fn diagnostic_result_slot_ready_take() -> usize {
    let slot = TaskResultSlot::new();
    slot.complete(Ok(DIAGNOSTIC_READY_VALUE));
    match slot.try_take_ready() {
        Some(Ok(value)) => value,
        _ => 0,
    }
}

/// Diagnostic-only pending spin miss path for benchmark attribution.
///
/// Unstable: exists only with the `result-diagnostics` feature and is not
/// covered by semver.
#[cfg(all(feature = "std", feature = "result-diagnostics"))]
pub fn diagnostic_result_slot_spin_miss() -> usize {
    let slot = TaskResultSlot::<usize>::new();
    let cell = &slot.cell;
    let mut misses = 0usize;
    for _ in 0..BlockingResultWait::SPIN_ATTEMPTS {
        if !cell.is_completed() {
            misses = misses.wrapping_add(1);
        }
        core::hint::spin_loop();
    }
    misses
}

/// Diagnostic-only waiter registration path for benchmark attribution.
///
/// Unstable: exists only with the `result-diagnostics` feature and is not
/// covered by semver.
#[cfg(all(feature = "std", feature = "result-diagnostics"))]
pub fn diagnostic_result_slot_register_waiter() -> usize {
    let slot = TaskResultSlot::<usize>::new();
    // SAFETY: `slot` is local, so this call is its only consumer.
    unsafe { slot.register_waiter() };
    usize::from(slot.has_registered_waiter())
}

/// Diagnostic-only waiting-result completion path for benchmark attribution.
///
/// Unstable: exists only with the `result-diagnostics` feature and is not
/// covered by semver.
#[cfg(all(feature = "std", feature = "result-diagnostics"))]
pub fn diagnostic_result_slot_complete_waiting() -> usize {
    let slot = TaskResultSlot::new();
    // SAFETY: `slot` is local, so this call is its only consumer.
    unsafe { slot.register_waiter() };
    slot.complete(Ok(DIAGNOSTIC_READY_VALUE));
    match slot.try_take_ready() {
        Some(Ok(value)) => value,
        _ => 0,
    }
}

// ── TaskHandle (std) ──────────────────────────────────────────────────────────

/// A handle to a task that may be running on another thread.
///
/// The handle can be consumed either by blocking [`join`](Self::join) or by
/// awaiting it. Both resolve to `None` if the task was detached, or if an
/// earlier poll already returned its result.
///
/// # Examples
///
/// ```
/// use core::future::Future;
/// use core::pin::Pin;
/// use core::task::{Context, Poll, Waker};
/// use moirai_core::{TaskHandle, TaskId};
///
/// let mut handle = TaskHandle::ready(TaskId::new(1), Ok(42usize));
/// let mut context = Context::from_waker(Waker::noop());
///
/// assert_eq!(
///     Pin::new(&mut handle).poll(&mut context),
///     Poll::Ready(Some(Ok(42))),
/// );
/// ```
#[cfg(feature = "std")]
#[allow(clippy::module_name_repetitions)]
pub struct TaskHandle<T> {
    id: TaskId,
    result_slot: Option<Arc<TaskResultSlot<T>>>,
}

#[cfg(feature = "std")]
impl<T> TaskHandle<T> {
    /// Creates a new pending task handle and its completion sender.
    #[must_use]
    pub fn new_pending(id: TaskId) -> (Self, TaskResultSender<T>) {
        let slot = Arc::new(TaskResultSlot::new());
        (
            Self {
                id,
                result_slot: Some(Arc::clone(&slot)),
            },
            TaskResultSender { slot: Some(slot) },
        )
    }

    /// Creates a new task handle from an existing result.
    #[must_use]
    pub fn ready(id: TaskId, result: Result<T, TaskError>) -> Self {
        let slot = Arc::new(TaskResultSlot::new());
        slot.complete(result);
        Self {
            id,
            result_slot: Some(slot),
        }
    }

    /// Creates a new detached task handle (no result channel).
    ///
    /// # Arguments
    /// * `id` - The unique identifier for this task
    ///
    /// # Returns
    /// A new detached task handle instance
    #[must_use]
    pub fn new_detached(id: TaskId) -> Self {
        Self {
            id,
            result_slot: None,
        }
    }

    /// Returns the task ID.
    ///
    /// # Returns
    /// The unique identifier for this task
    #[must_use]
    pub fn id(&self) -> TaskId {
        self.id
    }

    /// Waits for the task to complete and returns the result.
    ///
    /// # Returns
    /// - `Some(Ok(result))` if the task completed successfully
    /// - `Some(Err(error))` if the task failed with an error
    /// - `None` if the task was detached, or if an earlier poll already
    ///   returned its result
    #[must_use]
    pub fn join(mut self) -> Option<Result<T, TaskError>> {
        let slot = self.result_slot.take()?;
        // Fast path: a completed, untaken result needs only the take.
        if let Some(result) = slot.try_take_ready() {
            return Some(result);
        }
        // SAFETY: `join` consumes the only handle, and the completion sender
        // never waits, so this call is the slot's only consumer. `wait` returns
        // `None` only after a borrowed await already took the result.
        unsafe { slot.wait::<BlockingResultWait>() }
    }

    /// Checks if the task has finished execution.
    ///
    /// # Returns
    /// `true` if the task has completed (successfully or with error), `false` if still running
    #[must_use]
    pub fn is_finished(&self) -> bool {
        self.result_slot
            .as_ref()
            .is_some_and(|slot| slot.is_completed())
    }
}

/// Awaiting a handle resolves to the value [`TaskHandle::join`] returns,
/// without blocking the polling thread: `Some(result)` once the task
/// completes, or `None` if the task was detached or an earlier poll already
/// returned its result. Dropping a pending handle releases its waker and does
/// not cancel the task.
#[cfg(feature = "std")]
impl<T> core::future::Future for TaskHandle<T> {
    type Output = Option<Result<T, TaskError>>;

    fn poll(self: Pin<&mut Self>, context: &mut Context<'_>) -> Poll<Self::Output> {
        let handle = self.get_mut();
        let Some(slot) = handle.result_slot.as_ref() else {
            return Poll::Ready(None);
        };

        if !slot.is_completed() {
            // SAFETY: polling requires exclusive access to the handle, so this
            // is the slot's only consumer registration.
            unsafe { register_waker(&slot.cell, context.waker()) };

            // Re-check is load-bearing: a completion that raced in before the
            // registration saw no waiter and did not wake. See `ResultCell`.
            if !slot.is_completed() {
                return Poll::Pending;
            }
        }

        // Completed: the result, or `None` after an earlier poll took it. Only
        // the consumer moves `READY` to `TAKEN`, so a completed slot whose take
        // fails was taken earlier.
        Poll::Ready(slot.try_take_ready())
    }
}

#[cfg(feature = "std")]
impl<T> Drop for TaskHandle<T> {
    fn drop(&mut self) {
        let Some(slot) = self.result_slot.take() else {
            return;
        };
        // SAFETY: dropping the unique handle serializes the consumer side.
        let waiter = unsafe { slot.take_waiter() };
        // Consumer removal releases the atomic claim before destroying
        // caller-owned values. Their Rust destructors may block or unwind, so
        // only the library's ownership operation is bounded. Retain `slot`
        // across destruction because the waiter may complete this same cell.
        drop(waiter);
        drop(slot);
    }
}

// ── TaskResultSender (std) ────────────────────────────────────────────────────

/// Single-producer completion endpoint for a task result.
#[cfg(feature = "std")]
#[allow(clippy::module_name_repetitions)]
pub struct TaskResultSender<T> {
    slot: Option<Arc<TaskResultSlot<T>>>,
}

#[cfg(feature = "std")]
impl<T> TaskResultSender<T> {
    /// Complete the task result and wake any waiter.
    pub fn send(self, result: Result<T, TaskError>) {
        let mut sender = ManuallyDrop::new(self);
        if let Some(slot) = sender.slot.take() {
            slot.complete(result);
        }
    }
}

#[cfg(feature = "std")]
impl<T> Drop for TaskResultSender<T> {
    fn drop(&mut self) {
        if let Some(slot) = self.slot.take() {
            slot.complete(Err(TaskError::Cancelled));
        }
    }
}

// ── TaskHandle (no_std) ───────────────────────────────────────────────────────

/// A lightweight handle identifying a task in `no_std` environments.
#[cfg(not(feature = "std"))]
pub struct TaskHandle<T> {
    id: TaskId,
    _phantom: core::marker::PhantomData<T>,
}

#[cfg(not(feature = "std"))]
impl<T> TaskHandle<T> {
    /// Create a new task handle.
    pub fn new(id: TaskId) -> Self {
        Self {
            id,
            _phantom: core::marker::PhantomData,
        }
    }

    /// Create a new detached task handle (alias for new in no_std).
    pub fn new_detached(id: TaskId) -> Self {
        Self::new(id)
    }

    /// Get the task ID.
    pub fn id(&self) -> TaskId {
        self.id
    }
}

#[cfg(all(test, feature = "std"))]
mod tests;
