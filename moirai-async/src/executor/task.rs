//! Single-allocation, lock-free async task and its wake/poll/complete protocol.
//!
//! Each spawned task lives in **one** heap allocation (`TaskStorage<F, T>`)
//! combining:
//! - [`TaskHeader`]: intrusive reference count, 3-bit atomic scheduling state
//!   (`STATE_QUEUED | STATE_RUNNING | STATE_COMPLETED`), future-liveness flag,
//!   type-erased vtable, and a weak reference to the owning executor's run
//!   queue and reactor.
//! - [`AsyncResultSlot<T>`]: inline one-shot result handoff to [`AsyncHandle<T>`](crate::executor::AsyncHandle).
//! - `UnsafeCell<MaybeUninit<F>>`: inline pinned future storage, dropped eagerly
//!   the instant `poll` returns `Poll::Ready(output)` (or if `poll` unwinds).
//!
//! # Soundness invariants
//!
//! 1. **Single-allocation `#[repr(C)]` prefix.** `TaskStorage<F, T>` places
//!    `TaskHeadWithResult<T>` at offset 0 and `TaskHeadWithResult<T>` places
//!    `TaskHeader` at offset 0, so a raw pointer `NonNull<TaskHeader>` created
//!    from `Box::into_raw(Box::new(TaskStorage<F, T>))` retains full provenance
//!    over the entire allocation and projects soundly to both `TaskHeader` and
//!    `TaskHeadWithResult<T>` (and inside the monomorphized vtable, back to
//!    `TaskStorage<F, T>`). We never derive a wider pointer from a `&TaskHeader`
//!    reference.
//! 2. **Pinning.** The `TaskStorage<F, T>` allocation never moves after
//!    construction, so `Pin::new_unchecked` on the inline `F` is sound.
//! 3. **Exclusive polling (no `Mutex`).** The 3-bit atomic state word
//!    (`STATE_QUEUED | STATE_RUNNING | STATE_COMPLETED`) ensures at most one
//!    thread ever sets `STATE_RUNNING` and polls `F`, and a wake arriving while
//!    `STATE_RUNNING` is set only marks `STATE_QUEUED` without pushing a
//!    duplicate run-queue entry. When the poller finishes `Poll::Pending`, it
//!    atomically observes `STATE_QUEUED` and re-enqueues the task itself.
//! 4. **Single drop.** `future_live` is cleared strictly before calling
//!    `MaybeUninit::assume_init_drop`, so even a panicking `Future::drop`
//!    cannot trigger a double-drop on unwind or final deallocation.
//! 5. **Wakers.** Every `Waker` for a task wraps the same `NonNull<TaskHeader>`
//!    with one static `RawWakerVTable`, so `Waker::will_wake` is exact across
//!    polls, cloning bumps only the intrusive refcount, and polling uses a
//!    borrowed `ManuallyDrop<Waker>` (`waker_ref`) that performs zero atomic
//!    refcount updates unless the future clones it.

use crate::executor::core::ExecutorShared;
use crate::executor::result_slot::AsyncResultSlot;
use crate::executor::waker::waker_ref_from_raw;
use std::cell::UnsafeCell;
use std::future::Future;
use std::marker::PhantomData;
use std::mem::{ManuallyDrop, MaybeUninit};
use std::pin::Pin;
use std::ptr::NonNull;
use std::sync::Weak;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, Ordering, fence};
use std::task::{Context, Poll, Waker};

/// Task is queued in `run_queue` (when `!RUNNING`) or has a pending wake that
/// must be re-enqueued once the active poll returns `Pending` (when `RUNNING`).
pub(super) const STATE_QUEUED: u8 = 1 << 0;
/// A worker thread currently holds exclusive ownership to poll the inline future.
pub(super) const STATE_RUNNING: u8 = 1 << 1;
/// The future completed (`Poll::Ready`) or panicked; it must never be polled again.
pub(super) const STATE_COMPLETED: u8 = 1 << 2;

pub(super) struct TaskVTable {
    poll: unsafe fn(NonNull<TaskHeader>, &mut Context<'_>) -> bool,
    drop_future: unsafe fn(NonNull<TaskHeader>),
    dealloc: unsafe fn(NonNull<TaskHeader>),
}

struct TypedTaskVTable<F, T>(PhantomData<(F, T)>);

impl<F, T> TypedTaskVTable<F, T>
where
    F: Future<Output = T> + Send + 'static,
    T: Send + 'static,
{
    const VTABLE: TaskVTable = TaskVTable {
        poll: poll_task_storage::<F, T>,
        drop_future: drop_task_future::<F, T>,
        dealloc: dealloc_task_storage::<F, T>,
    };
}

/// Type-erased prefix stored at offset 0 of every [`TaskStorage`].
#[repr(C)]
pub(super) struct TaskHeader {
    pub(super) vtable: &'static TaskVTable,
    /// Number of live runnable/waker references (`TaskRef` + `Waker`).
    /// When this hits 0, the inline future can never be polled again and is
    /// dropped immediately, even if an [`AsyncHandle`](crate::executor::AsyncHandle) still exists.
    pub(super) task_refs: AtomicU32,
    /// Total live references (`task_refs` + the optional [`AsyncHandle`](crate::executor::AsyncHandle)).
    /// When this hits 0, the single [`TaskStorage`] allocation is freed.
    pub(super) total_refs: AtomicU32,
    pub(super) state: AtomicU8,
    pub(super) future_live: AtomicBool,
    pub(super) shared: Weak<ExecutorShared>,
}

#[cfg(target_pointer_width = "64")]
const _: () = assert!(
    std::mem::size_of::<TaskHeader>() <= 64,
    "TaskHeader must fit comfortably inside a single 64-byte cache line on 64-bit targets"
);

/// Prefix visible to [`AsyncHandle<T>`](crate::executor::AsyncHandle) without knowing the future type `F`.
#[repr(C)]
pub(super) struct TaskHeadWithResult<T> {
    pub(super) header: TaskHeader,
    pub(super) result_slot: AsyncResultSlot<T>,
}

/// Complete single-allocation backing storage for one spawned async task.
#[repr(C)]
struct TaskStorage<F, T> {
    head: TaskHeadWithResult<T>,
    future: UnsafeCell<MaybeUninit<F>>,
}

/// Type-erased intrusive reference-counted pointer to a [`TaskStorage`].
pub(super) struct TaskRef {
    ptr: NonNull<TaskHeader>,
}

// SAFETY: `TaskStorage<F, T>` is constructed under `F: Send + 'static` and
// `T: Send + 'static`. All header fields are atomic or `Sync`, `AsyncResultSlot<T>`
// is `Sync` when `T: Send`, and `future` is accessed exclusively under
// `STATE_RUNNING` or on unique teardown (`ref_count == 0`).
unsafe impl Send for TaskRef {}
// SAFETY: sharing `&TaskRef` only accesses atomic header fields or clones the
// intrusive refcount; mutable future access is serialized by `STATE_RUNNING`.
unsafe impl Sync for TaskRef {}

/// A borrowed task waker cannot escape the TaskRef that backs it or be
/// consumed as an owning Waker. Cloning through Deref acquires a new ref.
pub(super) struct BorrowedWaker<'a> {
    inner: ManuallyDrop<Waker>,
    owner: PhantomData<&'a TaskRef>,
}

impl std::ops::Deref for BorrowedWaker<'_> {
    type Target = Waker;

    fn deref(&self) -> &Waker {
        &self.inner
    }
}

impl TaskRef {
    /// Allocate one [`TaskStorage<F, T>`] with initial `ref_count = 2` and
    /// `state = STATE_QUEUED`, returning the run-queue handle and the typed
    /// handle for [`AsyncHandle<T>`](crate::executor::AsyncHandle).
    pub(super) fn allocate<F, T>(future: F, shared: Weak<ExecutorShared>) -> (Self, TypedTaskRef<T>)
    where
        F: Future<Output = T> + Send + 'static,
        T: Send + 'static,
    {
        let boxed = Box::new(TaskStorage::<F, T> {
            head: TaskHeadWithResult {
                header: TaskHeader {
                    vtable: &TypedTaskVTable::<F, T>::VTABLE,
                    task_refs: AtomicU32::new(1),
                    total_refs: AtomicU32::new(2),
                    state: AtomicU8::new(STATE_QUEUED),
                    future_live: AtomicBool::new(true),
                    shared,
                },
                result_slot: AsyncResultSlot::new(),
            },
            future: UnsafeCell::new(MaybeUninit::new(future)),
        });
        // Preserve full provenance of the entire `TaskStorage<F, T>` allocation.
        let raw = Box::into_raw(boxed).cast::<TaskHeader>();
        let ptr = NonNull::new(raw).expect("Box::into_raw must not return null");
        (
            Self { ptr },
            TypedTaskRef {
                ptr,
                _marker: PhantomData,
            },
        )
    }

    #[inline]
    pub(super) fn header(&self) -> &TaskHeader {
        // SAFETY: `self` owns a live intrusive reference to `TaskStorage`.
        unsafe { &*self.ptr.as_ptr() }
    }

    /// Mint a borrowed `Waker` backed by this live `TaskRef` without touching
    /// the atomic reference count unless the future clones it.
    #[inline]
    pub(super) fn waker_ref(&self) -> BorrowedWaker<'_> {
        BorrowedWaker {
            // SAFETY: the returned guard borrows this TaskRef. Its private
            // ManuallyDrop cannot be extracted through the shared view.
            inner: unsafe { waker_ref_from_raw(self.ptr) },
            owner: PhantomData,
        }
    }

    /// Increment both `task_refs` and `total_refs` for a new `TaskRef`/`Waker`.
    ///
    /// # Safety
    /// `ptr` must point to a live `TaskStorage` allocation with `task_refs >= 1`.
    #[inline]
    pub(super) unsafe fn increment_ref(ptr: NonNull<TaskHeader>) {
        // SAFETY: caller guarantees `ptr` points to a live `TaskHeader`.
        let prev_task = unsafe { (*ptr.as_ptr()).task_refs.fetch_add(1, Ordering::Relaxed) };
        // SAFETY: caller guarantees `ptr` points to a live `TaskHeader`.
        let prev_total = unsafe { (*ptr.as_ptr()).total_refs.fetch_add(1, Ordering::Relaxed) };
        if prev_task > i32::MAX as u32 || prev_total > i32::MAX as u32 {
            std::process::abort();
        }
    }

    /// Construct a [`TaskRef`] from an already-counted raw header pointer
    /// without touching the reference counts (ownership transfer).
    ///
    /// # Safety
    /// Caller transfers ownership of exactly one live `task_refs` + `total_refs` pair.
    #[inline]
    pub(super) unsafe fn from_raw(ptr: NonNull<TaskHeader>) -> Self {
        Self { ptr }
    }

    /// Clone a new [`TaskRef`] from a live raw header pointer.
    ///
    /// # Safety
    /// `ptr` must point to a live `TaskStorage` allocation with `task_refs >= 1`.
    #[inline]
    pub(super) unsafe fn clone_from_raw(ptr: NonNull<TaskHeader>) -> Self {
        // SAFETY: forwarded from caller contract.
        unsafe { Self::increment_ref(ptr) };
        Self { ptr }
    }

    /// Release one `TaskRef`/`Waker` reference: drops the inline future when
    /// `task_refs` hits 0, and frees the allocation when `total_refs` hits 0.
    ///
    /// # Safety
    /// Caller must transfer ownership of exactly one live `task_refs` + `total_refs` pair.
    #[inline]
    pub(super) unsafe fn decrement_ref(ptr: NonNull<TaskHeader>) {
        struct TotalRefGuard(NonNull<TaskHeader>);
        impl Drop for TotalRefGuard {
            #[inline]
            fn drop(&mut self) {
                // SAFETY: caller transferred one `total_refs` unit.
                unsafe { TaskRef::decrement_total_ref(self.0) };
            }
        }

        // Guard ensures `total_refs` is still decremented even if `Future::drop`
        // unwinds when the last `task_refs` drops.
        let _total_guard = TotalRefGuard(ptr);
        // SAFETY: `total_refs >= 1` stays held by `_total_guard` across this check.
        let prev_task = unsafe { (*ptr.as_ptr()).task_refs.fetch_sub(1, Ordering::Release) };
        if prev_task == 1 {
            fence(Ordering::Acquire);
            // SAFETY: `total_refs >= 1` stays held by `_total_guard`, so `TaskHeader` is live.
            let header = unsafe { ptr.as_ref() };
            // A pending task can lose its last waker without another poll.
            // The final task reference excludes all pollers. Normal completion
            // and PollPanicGuard already account for terminal tasks.
            if header.state.load(Ordering::Relaxed) & STATE_COMPLETED == 0
                && let Some(shared) = header.shared.upgrade()
            {
                shared.stats.tasks_pending.fetch_sub(1, Ordering::Relaxed);
            }
            let drop_future = header.vtable.drop_future;
            // SAFETY: `task_refs` hit 0 after Release/Acquire fence, so no
            // poller or waker remains; exclusive access to the inline future.
            unsafe { drop_future(ptr) };
        }
    }

    /// Release one `total_refs` unit (used by [`TypedTaskRef`] and after
    /// `decrement_ref`), freeing `TaskStorage` on the final drop.
    ///
    /// # Safety
    /// Caller must transfer ownership of exactly one live `total_refs` unit.
    #[inline]
    unsafe fn decrement_total_ref(ptr: NonNull<TaskHeader>) {
        // SAFETY: caller transfers one live `total_refs` unit.
        let prev = unsafe { (*ptr.as_ptr()).total_refs.fetch_sub(1, Ordering::Release) };
        if prev == 1 {
            fence(Ordering::Acquire);
            // Copy `dealloc` fn pointer before freeing so no `&TaskHeader`
            // reference remains live across `Box::from_raw`.
            // SAFETY: `prev == 1` + Acquire fence guarantees `TaskHeader` is still live and uniquely owned.
            let dealloc = unsafe { (*ptr.as_ptr()).vtable.dealloc };
            // SAFETY: `prev == 1` + Acquire fence guarantees unique ownership.
            unsafe { dealloc(ptr) };
        }
    }

    /// Poll the inline future.
    ///
    /// # Safety
    /// Caller must exclusively hold `STATE_RUNNING` for this task and ensure
    /// `STATE_COMPLETED` is not set.
    #[inline]
    pub(super) unsafe fn poll_inline(&self, context: &mut Context<'_>) -> bool {
        // SAFETY: `self` holds a live `TaskRef`, so `TaskHeader` and its static vtable are valid.
        let poll = unsafe { (*self.ptr.as_ptr()).vtable.poll };
        // SAFETY: forwarded from caller contract; `self.ptr` has full provenance.
        unsafe { poll(self.ptr, context) }
    }

    /// Drop the inline future in place if it is still live.
    ///
    /// # Safety
    /// Caller must hold exclusive access to the inline future (e.g. unwinding
    /// out of `poll_inline` while holding `STATE_RUNNING`).
    #[inline]
    pub(super) unsafe fn drop_future_inline(&self) {
        // SAFETY: `self` holds a live `TaskRef`, so `TaskHeader` and its static vtable are valid.
        let drop_future = unsafe { (*self.ptr.as_ptr()).vtable.drop_future };
        // SAFETY: forwarded from caller contract.
        unsafe { drop_future(self.ptr) };
    }
}

impl Clone for TaskRef {
    #[inline]
    fn clone(&self) -> Self {
        // SAFETY: `self` owns a live reference.
        unsafe { Self::clone_from_raw(self.ptr) }
    }
}

impl Drop for TaskRef {
    #[inline]
    fn drop(&mut self) {
        // SAFETY: `self` owns exactly one reference count unit.
        unsafe { Self::decrement_ref(self.ptr) };
    }
}

/// Typed intrusive reference held by [`AsyncHandle<T>`](crate::executor::AsyncHandle) to read the inline
/// [`AsyncResultSlot<T>`] without knowing the future type `F`.
pub(super) struct TypedTaskRef<T> {
    ptr: NonNull<TaskHeader>,
    _marker: PhantomData<T>,
}

// SAFETY: `TypedTaskRef<T>` only projects to `TaskHeadWithResult<T>::result_slot`
// (`AsyncResultSlot<T>`) and shares the intrusive refcount of `TaskStorage`.
unsafe impl<T: Send> Send for TypedTaskRef<T> {}
// SAFETY: `AsyncResultSlot<T>` is `Sync` when `T: Send`.
unsafe impl<T: Send> Sync for TypedTaskRef<T> {}

impl<T> TypedTaskRef<T> {
    #[inline]
    pub(super) fn result_slot(&self) -> &AsyncResultSlot<T> {
        let head_ptr = self.ptr.cast::<TaskHeadWithResult<T>>().as_ptr();
        // SAFETY: `TaskStorage<F, T>` is `#[repr(C)]` with `TaskHeadWithResult<T>`
        // at offset 0, `self.ptr` preserves full allocation provenance, and
        // `self` holds a live intrusive reference.
        unsafe { &(*head_ptr).result_slot }
    }
}

impl<T> Drop for TypedTaskRef<T> {
    #[inline]
    fn drop(&mut self) {
        // SAFETY: `self` owns exactly one `total_refs` unit.
        unsafe { TaskRef::decrement_total_ref(self.ptr) };
    }
}

unsafe fn poll_task_storage<F, T>(ptr: NonNull<TaskHeader>, context: &mut Context<'_>) -> bool
where
    F: Future<Output = T> + Send + 'static,
    T: Send + 'static,
{
    let storage = ptr.cast::<TaskStorage<F, T>>().as_ptr();
    // SAFETY: `ptr` owns a live `TaskStorage<F, T>`, caller holds `STATE_RUNNING`.
    if !unsafe { (*storage).head.header.future_live.load(Ordering::Relaxed) } {
        return true;
    }

    // SAFETY: `future_live` is true and `STATE_RUNNING` grants exclusive access
    // to `storage.future`.
    let future_slot = unsafe { (*storage).future.get() };
    // SAFETY: `future_live` is true, `STATE_RUNNING` grants exclusive mutable
    // access, and the heap allocation never moves so pinning is sound.
    let future = unsafe { Pin::new_unchecked((*future_slot).assume_init_mut()) };
    match future.poll(context) {
        Poll::Ready(output) => {
            // Clear `future_live` strictly before dropping `F` so a panicking
            // `Drop` cannot cause a double-drop on unwind or final teardown.
            // Publish `STATE_COMPLETED` before `result_slot.complete(output)`
            // so any woken `AsyncHandle` or synchronous waker callback already
            // observes completion rather than stale `STATE_RUNNING`.
            // SAFETY: caller holds `STATE_RUNNING` with exclusive access to
            // `storage.future`, and `storage` remains live across completion.
            unsafe {
                (*storage)
                    .head
                    .header
                    .future_live
                    .store(false, Ordering::Relaxed);
                (*future_slot).assume_init_drop();
                (*storage)
                    .head
                    .header
                    .state
                    .swap(STATE_COMPLETED, Ordering::AcqRel);
                (*storage).head.result_slot.complete(output);
            }
            true
        }
        Poll::Pending => false,
    }
}

unsafe fn drop_task_future<F, T>(ptr: NonNull<TaskHeader>)
where
    F: Future<Output = T> + Send + 'static,
    T: Send + 'static,
{
    struct AbortSlotGuard<T>(*const AsyncResultSlot<T>);
    impl<T> Drop for AbortSlotGuard<T> {
        #[inline]
        fn drop(&mut self) {
            // SAFETY: `TaskStorage<F, T>` remains live across `drop_task_future`;
            // `abort()` is idempotent and a no-op if `complete(output)` already
            // published the task result.
            unsafe { (*self.0).abort() };
        }
    }

    let storage = ptr.cast::<TaskStorage<F, T>>().as_ptr();
    // Ensure any awaiting `AsyncHandle<T>` is woken and unblocked even when
    // `F::drop` panics or when `future_live` was already cleared before a
    // panicking `Future::drop` on `Poll::Ready`.
    // SAFETY: `storage` is a live `TaskStorage<F, T>` for the duration of `drop_task_future`.
    let _abort_guard = AbortSlotGuard(unsafe { &raw const (*storage).head.result_slot });
    // SAFETY: caller has exclusive access to `future`; `swap(false)` guarantees
    // at-most-once drop even if `F::drop` unwinds.
    if unsafe {
        (*storage)
            .head
            .header
            .future_live
            .swap(false, Ordering::Relaxed)
    } {
        // SAFETY: `future_live` transitioned from `true` to `false` under exclusive access.
        unsafe {
            let future_slot = (*storage).future.get();
            (*future_slot).assume_init_drop();
        }
    }
}

unsafe fn dealloc_task_storage<F, T>(ptr: NonNull<TaskHeader>)
where
    F: Future<Output = T> + Send + 'static,
    T: Send + 'static,
{
    // SAFETY: `ref_count` reached 0 after Release/Acquire synchronization;
    // reconstruct the exact `Box<TaskStorage<F, T>>` allocated in `allocate`.
    let mut boxed = unsafe { Box::from_raw(ptr.cast::<TaskStorage<F, T>>().as_ptr()) };
    if *boxed.head.header.future_live.get_mut() {
        *boxed.head.header.future_live.get_mut() = false;
        // SAFETY: `future_live` was true and we hold unique ownership.
        unsafe { boxed.future.get_mut().assume_init_drop() };
    }
    drop(boxed);
}

#[cfg(test)]
mod tests {
    use super::TaskRef;
    use crate::executor::AsyncExecutor;
    use std::future::Future;
    use std::panic::{AssertUnwindSafe, catch_unwind};
    use std::pin::Pin;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex, Weak};
    use std::task::{Context, Poll, Waker};

    struct DropProbe {
        drops: Arc<AtomicUsize>,
        panic_on_drop: bool,
    }

    impl Drop for DropProbe {
        fn drop(&mut self) {
            self.drops.fetch_add(1, Ordering::SeqCst);
            if self.panic_on_drop {
                panic!("drop probe boom");
            }
        }
    }

    struct ReadyWithProbe {
        _probe: DropProbe,
    }

    impl Future for ReadyWithProbe {
        type Output = ();

        fn poll(self: Pin<&mut Self>, _context: &mut Context<'_>) -> Poll<()> {
            Poll::Ready(())
        }
    }

    struct YieldOnceWithProbe {
        _probe: DropProbe,
        waker_slot: Arc<Mutex<Option<Waker>>>,
        yielded: bool,
    }

    impl Future for YieldOnceWithProbe {
        type Output = ();

        fn poll(mut self: Pin<&mut Self>, context: &mut Context<'_>) -> Poll<()> {
            if !self.yielded {
                self.yielded = true;
                *self
                    .waker_slot
                    .lock()
                    .expect("captured-waker mutex must remain available") =
                    Some(context.waker().clone());
                Poll::Pending
            } else {
                // `_probe` stays live inside `self` across this return, so
                // observing `drops == 1` while `stale_waker` still owns the
                // task directly proves eager in-place future drop on `Poll::Ready`.
                Poll::Ready(())
            }
        }
    }

    #[test]
    fn completed_task_drops_future_captures_while_stale_waker_survives() {
        let executor = AsyncExecutor::new().expect("executor init must succeed");
        let drops = Arc::new(AtomicUsize::new(0));
        let captured_waker = Arc::new(Mutex::new(None::<Waker>));

        let _handle = executor.spawn(YieldOnceWithProbe {
            _probe: DropProbe {
                drops: Arc::clone(&drops),
                panic_on_drop: false,
            },
            waker_slot: Arc::clone(&captured_waker),
            yielded: false,
        });

        executor.process_pending_tasks();
        assert_eq!(drops.load(Ordering::SeqCst), 0);

        let stale_waker = captured_waker
            .lock()
            .expect("captured-waker mutex must remain available")
            .take()
            .expect("pending task must capture its waker");
        stale_waker.wake_by_ref();
        executor.process_pending_tasks();

        assert_eq!(
            drops.load(Ordering::SeqCst),
            1,
            "future captures must drop on Ready even while a stale waker holds the task alive"
        );
        drop(stale_waker);
        assert_eq!(drops.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn panicking_drop_on_ready_does_not_double_free() {
        let drops = Arc::new(AtomicUsize::new(0));
        let (task, handle_ref) = TaskRef::allocate(
            ReadyWithProbe {
                _probe: DropProbe {
                    drops: Arc::clone(&drops),
                    panic_on_drop: true,
                },
            },
            Weak::new(),
        );
        let waker = Waker::noop();
        let mut context = Context::from_waker(waker);

        let result = catch_unwind(AssertUnwindSafe(|| unsafe {
            task.poll_inline(&mut context)
        }));
        assert!(result.is_err(), "panicking drop must propagate");
        assert_eq!(drops.load(Ordering::SeqCst), 1);

        assert!(unsafe { task.poll_inline(&mut context) });
        drop(task);
        drop(handle_ref);
        assert_eq!(
            drops.load(Ordering::SeqCst),
            1,
            "dropping TaskRef after a panicking drop on Ready must not double-free"
        );
    }

    #[test]
    fn single_allocation_task_round_trips_result_waker_and_teardown() {
        let drops = Arc::new(AtomicUsize::new(0));
        let probe = DropProbe {
            drops: Arc::clone(&drops),
            panic_on_drop: false,
        };
        let (task, handle_ref) = TaskRef::allocate(
            async move {
                let _probe = probe;
                99usize
            },
            Weak::new(),
        );

        let borrowed_waker = task.waker_ref();
        let cloned_waker: Waker = (*borrowed_waker).clone();
        assert!(borrowed_waker.will_wake(&cloned_waker));

        let mut context = Context::from_waker(&borrowed_waker);
        assert!(unsafe { task.poll_inline(&mut context) });
        assert_eq!(
            drops.load(Ordering::SeqCst),
            1,
            "future must drop eagerly on Poll::Ready while handle and cloned waker survive"
        );
        assert_eq!(handle_ref.result_slot().try_take_ready(), Some(99));

        drop(task);
        // Stale wake after completion/no-executor must be safe under Miri.
        cloned_waker.wake_by_ref();
        drop(cloned_waker);
        drop(handle_ref);
        assert_eq!(drops.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn over_aligned_and_zst_tasks_preserve_layout_and_provenance() {
        #[repr(align(128))]
        struct AlignedFuture {
            val: u64,
        }

        #[repr(align(256))]
        #[derive(Debug, PartialEq, Eq)]
        struct AlignedOutput(u64);

        impl Future for AlignedFuture {
            type Output = AlignedOutput;

            fn poll(self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<Self::Output> {
                assert_eq!(
                    (&*self as *const Self as usize) % 128,
                    0,
                    "inline future must respect align(128)"
                );
                Poll::Ready(AlignedOutput(self.val))
            }
        }

        let (task, handle_ref) = TaskRef::allocate(AlignedFuture { val: 0xDEAD_BEEF }, Weak::new());
        let waker = task.waker_ref();
        let mut cx = Context::from_waker(&waker);
        assert!(unsafe { task.poll_inline(&mut cx) });
        assert_eq!(
            handle_ref.result_slot().try_take_ready(),
            Some(AlignedOutput(0xDEAD_BEEF))
        );
        drop(task);
        drop(handle_ref);

        // Zero-sized future returning zero-sized output.
        struct ZstFuture;
        impl Future for ZstFuture {
            type Output = ();
            fn poll(self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<()> {
                Poll::Ready(())
            }
        }
        let (zst_task, zst_handle) = TaskRef::allocate(ZstFuture, Weak::new());
        let zst_waker = zst_task.waker_ref();
        let mut zst_cx = Context::from_waker(&zst_waker);
        assert!(unsafe { zst_task.poll_inline(&mut zst_cx) });
        assert_eq!(zst_handle.result_slot().try_take_ready(), Some(()));
        drop(zst_task);
        drop(zst_handle);
    }

    #[test]
    fn concurrent_future_drop_panic_and_handle_teardown_are_sound() {
        let drops = Arc::new(AtomicUsize::new(0));
        let (task, handle_ref) = TaskRef::allocate(
            ReadyWithProbe {
                _probe: DropProbe {
                    drops: Arc::clone(&drops),
                    panic_on_drop: true,
                },
            },
            Weak::new(),
        );

        let cloned_waker: Waker = (*task.waker_ref()).clone();
        drop(task);

        // One thread drops the last task/waker ref (triggering a panicking
        // `Future::drop` via `task_refs == 0`), while the handle thread
        // concurrently polls `result_slot` and drops `TypedTaskRef`
        // (`total_refs`). Must neither race, double-free, nor leak under Miri.
        let t_waker = std::thread::spawn(move || {
            let res = catch_unwind(AssertUnwindSafe(move || {
                // Owned `wake()` exercises `wake_owned_raw` -> `decrement_ref`
                // on a dead executor, dropping the future and unwinding cleanly.
                cloned_waker.wake();
            }));
            assert!(res.is_err(), "panicking Future::drop must propagate");
        });

        let t_handle = std::thread::spawn(move || {
            let _ = handle_ref.result_slot().try_take_ready();
            let noop = Waker::noop();
            // SAFETY: single consumer for `result_slot`.
            unsafe { handle_ref.result_slot().register_waker(noop) };
            let _ = unsafe { handle_ref.result_slot().take_waker() };
            drop(handle_ref);
        });

        t_waker.join().expect("waker thread joins");
        t_handle.join().expect("handle thread joins");
        assert_eq!(
            drops.load(Ordering::SeqCst),
            1,
            "future must drop exactly once across concurrent task_refs/total_refs teardown"
        );
    }
}
