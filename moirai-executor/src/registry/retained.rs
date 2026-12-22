//! Executor retention of live async tasks, stored beside their registry slots.
//!
//! A handle-bearing async task is retained by the executor from admission until
//! its settlement finishes (ADR 0084). The retention is one strong reference to
//! the task, published in a cell parallel to the task's registry slot, so
//! admission and settlement touch only that task's own cache line and never a
//! process-wide table. `cancel_task` reaches the cell through the registry
//! lookup it already makes, and shutdown reaches every live cell by walking the
//! resident blocks.
//!
//! A block allocates its cells when it admits its first retained task, so a
//! block of synchronous or detached work carries none. A cell holds a thin
//! pointer to a [`RetainHeader`] inside the task; the header's table recovers
//! the task, so every function here compiles once whatever future types the
//! executor runs.
//!
//! # Cell protocol
//!
//! The cell word is null, a published header pointer, or that pointer with
//! [`LOCKED`] set. Only the task's single remover writes null, and only the
//! registration writes a pointer into a null cell. A reader sets [`LOCKED`]
//! while it mints a waker from the retained reference, which runs no user
//! code, and restores the pointer; the remover waits for the bit to clear, so
//! no reader ever dereferences a header after its retention is released. The
//! remover's clearing exchange is its last access to the cell: a block retires
//! only after observing every token released and every cell null.

use std::{
    ptr::NonNull,
    sync::atomic::{AtomicPtr, Ordering},
    task::Waker,
};

use moirai_core::error::TaskError;

/// Tag bit of a cell word whose waker is being minted.
const LOCKED: usize = 1;

/// Type-erased operations on an async task.
///
/// Each function takes the task's [`RetainedTask`] header pointer. The
/// retention cell uses the reference-counting entries; queued poll jobs and
/// the task's own future-independent code use `poll` and `complete`, so that
/// code compiles once whatever future types the executor runs.
#[derive(Debug)]
pub(crate) struct RetainVTable {
    /// Take one new strong reference to the task.
    pub(crate) acquire: unsafe fn(RetainedTask),
    /// Release one strong reference to the task. May run its destructor.
    pub(crate) release: unsafe fn(RetainedTask),
    /// Mint a waker that owns one new strong reference to the task.
    /// Runs no user code.
    pub(crate) waker: unsafe fn(RetainedTask) -> Waker,
    /// Poll the task on `worker_id`, consuming the strong reference that its
    /// queued poll job owned; see [`OwnedTask::poll`].
    pub(crate) poll: unsafe fn(RetainedTask, usize),
    /// Settle the task with `error` without polling it: `Cancelled` settles
    /// it cancelled, any other error settles it failed. The caller keeps the
    /// task live and exclusively owns a `QUEUED` epoch whose poll job the
    /// scheduler refused.
    pub(crate) complete: unsafe fn(RetainedTask, TaskError),
}

/// The header a retained task embeds: its type-erased operation table.
///
/// A cell points at this field rather than at the task, so the cell stays one
/// word wide and readers need no type information to find the table.
pub(crate) type RetainHeader = &'static RetainVTable;

/// A thin pointer to the [`RetainHeader`] inside a live task.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RetainedTask(NonNull<RetainHeader>);

impl RetainedTask {
    /// Wrap the address of a task's header.
    ///
    /// # Safety
    ///
    /// `header` points at the [`RetainHeader`] field of a task whose table
    /// functions accept exactly this pointer, and derives its provenance from
    /// the whole task allocation, so the table can recover the task from it.
    pub(crate) const unsafe fn from_header(header: NonNull<RetainHeader>) -> Self {
        Self(header)
    }

    /// The header address.
    pub(crate) const fn header(self) -> NonNull<RetainHeader> {
        self.0
    }

    /// # Safety
    ///
    /// The task is live.
    unsafe fn vtable(self) -> &'static RetainVTable {
        // SAFETY: the caller keeps the task live; the header is written at
        // construction and never mutated.
        unsafe { *self.0.as_ptr() }
    }

    /// Take one strong reference for the retention.
    ///
    /// # Safety
    ///
    /// The task is live.
    pub(crate) unsafe fn acquire(self) {
        // SAFETY: forwarded from the caller.
        unsafe { (self.vtable().acquire)(self) }
    }

    /// Release the retention's strong reference.
    ///
    /// # Safety
    ///
    /// The caller owns one strong reference to the task, released here.
    pub(crate) unsafe fn release(self) {
        // SAFETY: the owned reference keeps the task live until the call.
        unsafe { (self.vtable().release)(self) }
    }

    /// # Safety
    ///
    /// The task is live.
    unsafe fn waker(self) -> Waker {
        // SAFETY: forwarded from the caller.
        unsafe { (self.vtable().waker)(self) }
    }

    /// Settle the task with `error` without polling it.
    ///
    /// # Safety
    ///
    /// As for [`RetainVTable::complete`].
    pub(crate) unsafe fn complete(self, error: TaskError) {
        // SAFETY: forwarded from the caller.
        unsafe { (self.vtable().complete)(self, error) }
    }
}

/// One strong reference to a task, released on drop.
///
/// A queued poll job owns one, so every future type schedules the same job
/// type: the job reaches the task's poll through its table, and a job dropped
/// unrun releases the reference as the task's own `Arc` would.
#[derive(Debug)]
pub(crate) struct OwnedTask(RetainedTask);

impl OwnedTask {
    /// Take ownership of one strong reference to `task`.
    ///
    /// # Safety
    ///
    /// The caller transfers one strong reference to `task` that it owns.
    pub(crate) const unsafe fn from_acquired(task: RetainedTask) -> Self {
        Self(task)
    }

    /// Poll the task on `worker_id`, consuming the reference.
    pub(crate) fn poll(self, worker_id: usize) {
        let task = std::mem::ManuallyDrop::new(self).0;
        // SAFETY: the owned reference keeps the task live and moves into the
        // table's poll, which releases it.
        unsafe { (task.vtable().poll)(task, worker_id) }
    }
}

impl Drop for OwnedTask {
    fn drop(&mut self) {
        // SAFETY: this value owns one strong reference, released once here.
        unsafe { self.0.release() }
    }
}

// SAFETY: a retained task is `Send + Sync` (the executor's future state is),
// and the pointer is only dereferenced under the cell protocol.
unsafe impl Send for RetainedTask {}
// SAFETY: see above.
unsafe impl Sync for RetainedTask {}

/// One task's retention cell.
#[derive(Debug)]
pub(crate) struct RetainedCell(AtomicPtr<RetainHeader>);

impl RetainedCell {
    pub(super) const fn new() -> Self {
        Self(AtomicPtr::new(std::ptr::null_mut()))
    }

    /// Publish the task's retention into this empty cell.
    ///
    /// The release store pairs with the acquire loads of readers. A caller
    /// that must order publication against another flag (shutdown's closed
    /// flag) issues its own fence after this call.
    ///
    /// # Safety
    ///
    /// The cell is empty and belongs to `task`'s registry slot, and one strong
    /// reference to `task` is owned by the cell until [`Self::take`] returns
    /// it.
    pub(crate) unsafe fn publish(&self, task: RetainedTask) {
        debug_assert!(
            self.0.load(Ordering::Relaxed).is_null(),
            "a task id is retained at most once"
        );
        self.0.store(task.header().as_ptr(), Ordering::Release);
    }

    /// Remove the retention, returning the strong reference it owned.
    ///
    /// Waits for a reader minting a waker to finish. The successful exchange
    /// is the last access to the cell, so a caller may not touch it again.
    pub(crate) fn take(&self) -> Option<RetainedTask> {
        let mut spins = 0_usize;
        loop {
            let current = self.0.load(Ordering::Acquire);
            if current.is_null() {
                return None;
            }
            if current.addr() & LOCKED == 0 {
                if self
                    .0
                    .compare_exchange_weak(
                        current,
                        std::ptr::null_mut(),
                        Ordering::AcqRel,
                        Ordering::Acquire,
                    )
                    .is_ok()
                {
                    // SAFETY: a published word is a non-null header pointer
                    // and `LOCKED` is clear.
                    return Some(RetainedTask(unsafe { NonNull::new_unchecked(current) }));
                }
            } else {
                backoff(&mut spins);
            }
        }
    }

    /// Mint a waker for the retained task, if one is retained.
    ///
    /// The cell stays locked only while the waker is minted, which takes a
    /// reference count and runs no user code; the caller wakes it unlocked.
    pub(crate) fn waker(&self) -> Option<Waker> {
        let mut spins = 0_usize;
        loop {
            let current = self.0.load(Ordering::Acquire);
            if current.is_null() {
                return None;
            }
            if current.addr() & LOCKED != 0 {
                backoff(&mut spins);
                continue;
            }
            let locked = current.map_addr(|address| address | LOCKED);
            if self
                .0
                .compare_exchange_weak(current, locked, Ordering::Acquire, Ordering::Relaxed)
                .is_err()
            {
                continue;
            }
            // SAFETY: the word was a published, unlocked header pointer, and
            // the lock bars the remover from releasing the cell's reference
            // until it is cleared below, so the task is live.
            let waker = unsafe { RetainedTask(NonNull::new_unchecked(current)).waker() };
            // Only this reader may change a locked word, so restoring the
            // pointer cannot lose a write.
            self.0.store(current, Ordering::Release);
            return Some(waker);
        }
    }

    /// Whether no task is retained here.
    ///
    /// An acquire load: a null observed here follows the remover's last access.
    pub(super) fn is_empty(&self) -> bool {
        self.0.load(Ordering::Acquire).is_null()
    }
}

/// Bounded spin, then yield: the lock is held only to bump a reference count,
/// but a preempted holder must never deadlock a contender.
fn backoff(spins: &mut usize) {
    if *spins < 16 {
        std::hint::spin_loop();
    } else {
        std::thread::yield_now();
    }
    *spins += 1;
}
