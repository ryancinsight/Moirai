//! Scheduled job representation.

use core::{
    marker::PhantomData,
    mem::{ManuallyDrop, MaybeUninit, align_of, size_of},
    ptr,
};
use std::any::Any;
use std::panic::{AssertUnwindSafe, catch_unwind};

const INLINE_JOB_WORDS: usize = 15;

/// Job stored inside worker queues.
pub(crate) struct ScheduledJob {
    job: InlineJob,
}

struct JobVTable {
    execute: unsafe fn(*mut InlineJobStorage, usize) -> bool,
    drop: unsafe fn(*mut InlineJobStorage),
}

#[repr(C)]
pub(crate) struct InlineJob {
    storage: InlineJobStorage,
    vtable: &'static JobVTable,
}

const _: () = {
    assert!(size_of::<InlineJobStorage>() == INLINE_JOB_WORDS * size_of::<usize>());
    assert!(size_of::<InlineJob>() == (INLINE_JOB_WORDS + 1) * size_of::<usize>());
    assert!(size_of::<ScheduledJob>() == size_of::<InlineJob>());
    assert!(size_of::<Option<ScheduledJob>>() == size_of::<ScheduledJob>());
};

#[repr(C)]
struct InlineJobStorage {
    words: [MaybeUninit<usize>; INLINE_JOB_WORDS],
}

struct ScopedJob<F, Complete> {
    task: F,
    complete: Complete,
}

impl ScheduledJob {
    /// Create a scheduled job from a worker-aware closure.
    pub(crate) fn new<F>(task: F) -> Self
    where
        F: FnOnce(usize) + Send + 'static,
    {
        // A `const` condition lets the compiler skip instantiating the
        // branch a job type never takes, the boxed wrapper or the inline write.
        if const { inline_job_fits::<F>() } {
            Self {
                job: InlineJob::new(task),
            }
        } else {
            Self {
                job: InlineJob::new(boxed_job(task)),
            }
        }
    }

    /// Create a scheduled job from a scoped worker-aware closure.
    ///
    /// # Safety
    ///
    /// The caller must prove that every queued job is either executed or
    /// dropped before the borrowed scope ends.
    pub(crate) unsafe fn new_scoped<'scope, F>(task: F) -> Self
    where
        F: FnOnce(usize) + Send + 'scope,
    {
        // A `const` condition lets the compiler skip instantiating the
        // branch a job type never takes, the boxed wrapper or the inline write.
        if const { inline_job_fits::<F>() } {
            Self {
                job: InlineJob::new(task),
            }
        } else {
            Self {
                job: InlineJob::new(boxed_job(task)),
            }
        }
    }

    /// Create a scoped job whose completion is published after task teardown.
    ///
    /// `complete` runs after the borrowing task's call frame and captures have
    /// been destroyed. If the queued job is dropped without execution, the
    /// completion closure is dropped without being called.
    ///
    /// # Safety
    ///
    /// The caller must prove that every queued job is either executed or
    /// dropped before the borrowed scope ends. `complete` must release the
    /// scope's corresponding pending-task registration when called or dropped.
    pub(crate) unsafe fn new_scoped_with_completion<'scope, F, Complete>(
        task: F,
        complete: Complete,
    ) -> Self
    where
        F: FnOnce(usize) + Send + 'scope,
        Complete: FnOnce(bool) + Send + 'scope,
    {
        Self {
            job: InlineJob::new_scoped(task, complete),
        }
    }

    pub(crate) fn execute(self, worker_id: usize) -> bool {
        self.job.execute(worker_id)
    }
}

struct InlineVTable<F>(PhantomData<F>);
impl<F: FnOnce(usize) + Send> InlineVTable<F> {
    const VTABLE: JobVTable = JobVTable {
        execute: execute_inline::<F>,
        drop: drop_inline::<F>,
    };
}
struct ScopedVTable<F, C>(PhantomData<(F, C)>);
impl<F: FnOnce(usize) + Send, C: FnOnce(bool) + Send> ScopedVTable<F, C> {
    const INLINE: JobVTable = JobVTable {
        execute: execute_scoped_inline::<F, C>,
        drop: drop_inline::<ScopedJob<F, C>>,
    };
    const BOXED: JobVTable = JobVTable {
        execute: execute_boxed_scoped::<F, C>,
        drop: drop_inline::<Box<ScopedJob<F, C>>>,
    };
}

impl InlineJob {
    fn new<F: FnOnce(usize) + Send>(task: F) -> Self {
        Self::new_with(task, &InlineVTable::<F>::VTABLE)
    }

    fn new_scoped<F: FnOnce(usize) + Send, Complete: FnOnce(bool) + Send>(
        task: F,
        complete: Complete,
    ) -> Self {
        let scoped = ScopedJob { task, complete };
        if const { inline_job_fits::<ScopedJob<F, Complete>>() } {
            Self::new_with(scoped, &ScopedVTable::<F, Complete>::INLINE)
        } else {
            Self::new_with(Box::new(scoped), &ScopedVTable::<F, Complete>::BOXED)
        }
    }

    fn new_with<F: Send>(task: F, vtable: &'static JobVTable) -> Self {
        // Checked in release too: UB-critical precondition if `F` exceeds
        // storage. Both operands are const so this folds away when `F` fits.
        // It stays a runtime assert: callers branch on `if const`, but
        // skipping the untaken branch is a compiler optimisation, not a
        // language guarantee, so a `const` assert could still fire there.
        assert!(inline_job_fits::<F>());
        let mut job = Self {
            storage: InlineJobStorage::new(),
            vtable,
        };
        // SAFETY: `inline_job_fits` proves size and alignment fit the storage.
        unsafe { job.storage.as_mut_ptr::<F>().write(task) };
        job
    }

    fn execute(self, worker_id: usize) -> bool {
        let mut this = ManuallyDrop::new(self);
        let execute = this.vtable.execute;
        // SAFETY: `InlineJob::new_with` initialized `storage` as the exact
        // type matching `vtable.execute`. `ManuallyDrop` suppresses
        // `InlineJob::drop` both on normal return and if a scoped
        // completion callback unwinds after `storage` has been moved out.
        unsafe { execute(&mut this.storage, worker_id) }
    }
}

impl Drop for InlineJob {
    fn drop(&mut self) {
        // Lifecycle-token cleanup may notify arbitrary waiter code. Keep that
        // callback inside the job boundary's guarded panic disposal path.
        let drop_fn = self.vtable.drop;
        run_caught(|| {
            // SAFETY: `execute` consumes `self` via `ManuallyDrop`, so `drop`
            // runs only when the job was never executed.
            unsafe { drop_fn(&mut self.storage) };
        });
    }
}

impl InlineJobStorage {
    fn new() -> Self {
        Self {
            words: [MaybeUninit::uninit(); INLINE_JOB_WORDS],
        }
    }

    fn as_mut_ptr<T>(&mut self) -> *mut T {
        self.words.as_mut_ptr().cast::<T>()
    }
}

const fn inline_job_fits<F>() -> bool {
    size_of::<F>() <= size_of::<InlineJobStorage>()
        && align_of::<F>() <= align_of::<InlineJobStorage>()
}

fn boxed_job<F>(task: F) -> impl FnOnce(usize) + Send
where
    F: FnOnce(usize) + Send,
{
    let task = Box::new(task);
    move |worker_id| task(worker_id)
}

/// Run `task`, reporting whether it returned.
///
/// A panic payload is dropped here, inside a second catch: a payload whose `Drop`
/// panics would otherwise unwind out of the job past the completion accounting
/// (a scope waiter would then return while scoped jobs still borrow its frame),
/// so that case aborts, as `std::thread::scope` does.
pub(crate) fn run_caught(task: impl FnOnce()) -> bool {
    match catch_unwind(AssertUnwindSafe(task)) {
        Ok(()) => true,
        Err(payload) => {
            dispose_caught(payload);
            false
        }
    }
}

/// Drop a caught panic payload, aborting if its `Drop` panics.
///
/// Shared by every job type, so the second catch is compiled once rather
/// than once per closure passed to [`run_caught`].
#[cold]
#[inline(never)]
fn dispose_caught(payload: Box<dyn Any + Send>) {
    if catch_unwind(AssertUnwindSafe(move || drop(payload))).is_err() {
        std::process::abort();
    }
}

unsafe fn execute_inline<F>(storage: *mut InlineJobStorage, worker_id: usize) -> bool
where
    F: FnOnce(usize) + Send,
{
    // SAFETY: `InlineJob::new` initialized this storage as `F`; execute reads
    // it exactly once before marking the inline job consumed.
    let task = unsafe { ptr::read((*storage).as_mut_ptr::<F>()) };
    run_caught(|| task(worker_id))
}

unsafe fn execute_scoped_inline<F, Complete>(
    storage: *mut InlineJobStorage,
    worker_id: usize,
) -> bool
where
    F: FnOnce(usize) + Send,
    Complete: FnOnce(bool) + Send,
{
    let ScopedJob { task, complete } = {
        // SAFETY: `InlineJob::new_scoped` initialized the storage with this exact
        // scoped wrapper type and execution consumes it once.
        unsafe { ptr::read((*storage).as_mut_ptr::<ScopedJob<F, Complete>>()) }
    };
    let succeeded = run_scoped_task(task, worker_id);
    complete(succeeded);
    succeeded
}

unsafe fn execute_boxed_scoped<F, Complete>(
    storage: *mut InlineJobStorage,
    worker_id: usize,
) -> bool
where
    F: FnOnce(usize) + Send,
    Complete: FnOnce(bool) + Send,
{
    // SAFETY: `InlineJob::new_scoped` initialized the storage with a box of
    // this exact scoped wrapper type and execution consumes it once.
    let scoped = unsafe { ptr::read((*storage).as_mut_ptr::<Box<ScopedJob<F, Complete>>>()) };
    let ScopedJob { task, complete } = *scoped;
    let succeeded = run_scoped_task(task, worker_id);
    complete(succeeded);
    succeeded
}

/// Run a scoped job's task and drop its captures, reporting whether it returned.
///
/// The completion callback is deliberately not a parameter. `complete` releases
/// the scope waiter, which may then free the frame the task borrows from; a
/// by-value argument holding those borrows stays protected until its function
/// returns, so calling `complete` from inside this function would free the
/// borrowed frame while the protection is live. The callers invoke `complete`
/// after this returns, when nothing borrowing the scope remains.
fn run_scoped_task<F>(task: F, worker_id: usize) -> bool
where
    F: FnOnce(usize) + Send,
{
    run_caught(move || task(worker_id))
}

unsafe fn drop_inline<F>(storage: *mut InlineJobStorage) {
    // SAFETY: called only when the inline job was not consumed.
    unsafe {
        ptr::drop_in_place((*storage).as_mut_ptr::<F>());
    }
}

#[cfg(test)]
mod scoped_tests;

#[cfg(test)]
mod tests {
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };

    use super::{INLINE_JOB_WORDS, InlineJob, InlineJobStorage, ScheduledJob, inline_job_fits};

    struct DropCounter {
        drops: Arc<AtomicUsize>,
    }

    impl Drop for DropCounter {
        fn drop(&mut self) {
            self.drops.fetch_add(1, Ordering::Relaxed);
        }
    }

    struct OversizedCapture {
        counter: DropCounter,
        padding: [usize; INLINE_JOB_WORDS],
    }

    impl OversizedCapture {
        fn run(self, worker_id: usize) {
            assert_eq!(self.padding[0], worker_id);
            drop(self.counter);
        }
    }

    #[repr(align(16))]
    struct OverAlignedCapture {
        counter: DropCounter,
    }

    impl OverAlignedCapture {
        fn run(self, worker_id: usize) {
            assert_eq!(worker_id, 0);
            drop(self.counter);
        }
    }

    enum ExpectedStorage {
        Inline,
        Boxed,
    }

    fn assert_dropped_once_before_and_after_execution<F, M>(expected: ExpectedStorage, make_task: M)
    where
        F: FnOnce(usize) + Send + 'static,
        M: Fn(Arc<AtomicUsize>) -> F,
    {
        match expected {
            ExpectedStorage::Inline => assert!(inline_job_fits::<F>()),
            ExpectedStorage::Boxed => assert!(!inline_job_fits::<F>()),
        }

        let unexecuted_drops = Arc::new(AtomicUsize::new(0));
        drop(ScheduledJob::new(make_task(Arc::clone(&unexecuted_drops))));
        assert_eq!(unexecuted_drops.load(Ordering::Relaxed), 1);

        let executed_drops = Arc::new(AtomicUsize::new(0));
        let job = ScheduledJob::new(make_task(Arc::clone(&executed_drops)));
        assert!(job.execute(0));
        assert_eq!(executed_drops.load(Ordering::Relaxed), 1);
    }

    fn scheduled_job_requiring_box<F>(task: F) -> ScheduledJob
    where
        F: FnOnce(usize) + Send + 'static,
    {
        assert!(!inline_job_fits::<F>());
        ScheduledJob::new(task)
    }

    #[test]
    fn inline_job_uses_natural_alignment_with_same_capacity() {
        let word_size = core::mem::size_of::<usize>();

        assert_eq!(
            core::mem::size_of::<InlineJobStorage>(),
            INLINE_JOB_WORDS * word_size
        );
        assert_eq!(
            core::mem::size_of::<InlineJob>(),
            (INLINE_JOB_WORDS + 1) * word_size
        );
        assert_eq!(
            core::mem::size_of::<ScheduledJob>(),
            core::mem::size_of::<InlineJob>()
        );
        assert_eq!(
            core::mem::size_of::<Option<ScheduledJob>>(),
            core::mem::size_of::<ScheduledJob>()
        );
        assert_eq!(
            core::mem::align_of::<InlineJob>(),
            core::mem::align_of::<InlineJobStorage>()
        );
    }

    #[test]
    fn small_job_uses_inline_storage() {
        let observed = Arc::new(AtomicUsize::new(0));
        let job = {
            let observed = Arc::clone(&observed);
            ScheduledJob::new(move |worker_id| {
                observed.store(worker_id + 1, Ordering::Relaxed);
            })
        };

        assert!(job.execute(6));
        assert_eq!(observed.load(Ordering::Relaxed), 7);
    }

    #[test]
    fn oversized_job_uses_boxed_inline_trampoline() {
        let observed = Arc::new(AtomicUsize::new(0));
        let job = {
            let observed = Arc::clone(&observed);
            let values = [1usize; INLINE_JOB_WORDS + 1];
            assert!(core::mem::size_of_val(&values) > core::mem::size_of::<InlineJobStorage>());
            ScheduledJob::new(move |worker_id| {
                observed.store(values[0] + worker_id, Ordering::Relaxed);
            })
        };

        assert!(job.execute(4));
        assert_eq!(observed.load(Ordering::Relaxed), 5);
    }

    #[test]
    fn maximum_inline_capacity_job_uses_inline_storage() {
        let values = [1usize; INLINE_JOB_WORDS];
        let job = ScheduledJob::new(move |worker_id| {
            assert_eq!(values[worker_id], 1);
        });

        assert!(job.execute(0));
    }

    #[test]
    fn over_aligned_job_uses_typed_boxed_trampoline() {
        let observed = Arc::new(AtomicUsize::new(0));
        #[repr(align(16))]
        struct ObservedCapture(Arc<AtomicUsize>);

        impl ObservedCapture {
            fn record(self, worker_id: usize) {
                self.0.store(worker_id + 1, Ordering::Relaxed);
            }
        }

        let capture = ObservedCapture(Arc::clone(&observed));
        let job = scheduled_job_requiring_box(move |worker_id| capture.record(worker_id));

        assert!(job.execute(8));
        assert_eq!(observed.load(Ordering::Relaxed), 9);
    }

    #[test]
    fn inline_job_drops_capture_once_before_and_after_execution() {
        assert_dropped_once_before_and_after_execution(ExpectedStorage::Inline, |drops| {
            let counter = DropCounter { drops };
            move |_| drop(counter)
        });
    }

    #[test]
    fn oversized_job_drops_capture_once_before_and_after_execution() {
        assert_dropped_once_before_and_after_execution(ExpectedStorage::Boxed, |drops| {
            let capture = OversizedCapture {
                counter: DropCounter { drops },
                padding: [0; INLINE_JOB_WORDS],
            };
            move |worker_id| capture.run(worker_id)
        });
    }

    #[test]
    fn over_aligned_job_drops_capture_once_before_and_after_execution() {
        assert_dropped_once_before_and_after_execution(ExpectedStorage::Boxed, |drops| {
            let capture = OverAlignedCapture {
                counter: DropCounter { drops },
            };
            move |worker_id| capture.run(worker_id)
        });
    }

    #[test]
    fn inline_job_reports_panic_as_failure() {
        let job = ScheduledJob::new(|_| panic!("job panic"));

        assert!(!job.execute(0));
    }
}
