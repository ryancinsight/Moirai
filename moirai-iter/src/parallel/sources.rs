use super::{
    CollectConsumer, Consumer, IndexedParallelIterator, IntoParallelIterator, ParallelExtend,
    ParallelIterator,
};
use moirai_executor::{SyncTask, global};
use std::cell::UnsafeCell;
use std::ops::ControlFlow;
use std::sync::atomic::{AtomicBool, Ordering};

mod borrowed;
mod range;
pub use borrowed::{RefVecParIter, VecRefParIter};
pub use range::RangeStep;

/// Minimum source size for scheduler-backed non-indexed driving.
///
/// Smaller sources stay on the existing recursive consumer path so dispatch
/// overhead does not dominate the work. Larger vector-backed sources split at
/// each drive level and run one branch through the nesting-safe scheduler
/// scope; child drives stop at the same threshold.
pub(super) const PARALLEL_DRIVE_THRESHOLD: usize = 1024;

/// Drive `left` and `right` as the two halves of one split, `left` on a
/// scheduler lane and `right` on the caller, and combine their results in
/// logical order.
///
/// [`join_branches`] is generic over both branch types and uses a
/// zero-allocation [`ClaimOnceBranch`] so the left branch runs at most once
/// across the worker lane and any shutdown fallback with static dispatch.
fn drive_split<I, C, R>(left: I, right: I, left_consumer: C, right_consumer: C) -> R
where
    I: ParallelIterator,
    C: Consumer<I::Item, Result = R> + Send + Sync,
    R: Send,
{
    let mut left = SplitBranch::new(left, left_consumer);
    let mut right = SplitBranch::new(right, right_consumer);
    join_branches(&mut left, &mut right);
    C::combine(left.into_result(), right.into_result())
}

/// One half of a split drive: its unconsumed input, then its result.
///
/// Both halves of a split have the same type, so one `run` serves the left and
/// the right branch of a pipeline.
struct SplitBranch<I, C, R> {
    work: Option<(I, C)>,
    result: Option<R>,
}

impl<I, C, R> SplitBranch<I, C, R> {
    #[inline]
    fn new(input: I, consumer: C) -> Self {
        Self {
            work: Some((input, consumer)),
            result: None,
        }
    }

    #[inline]
    fn into_result(self) -> R {
        match self.result {
            Some(result) => result,
            None => branch_never_ran(),
        }
    }
}

/// A split-drive branch that consumes its input on the first call and does
/// nothing on later ones.
///
/// The shutdown fallback in [`join_branches`] may call a branch that the
/// scheduler already ran, so running twice must be harmless.
trait RunBranch: Send {
    fn run(&mut self);
}

impl<I, C, R> RunBranch for SplitBranch<I, C, R>
where
    I: ParallelIterator,
    C: Consumer<I::Item, Result = R> + Send + Sync,
    R: Send,
{
    fn run(&mut self) {
        if let Some((input, consumer)) = self.work.take() {
            self.result = Some(consumer.consume(input));
        }
    }
}

#[cold]
#[inline(never)]
fn branch_never_ran() -> ! {
    panic!("invariant: parallel iterator split branch must complete")
}

/// Zero-allocation single-claim wrapper around the left split branch.
///
/// Avoids a heap-allocated `std::sync::Mutex` (such as Darwin's lazy
/// `pthread_mutex_t` box) at every recursive split level while still
/// guaranteeing the left branch executes at most once across the worker lane
/// and the shutdown fallback.
struct ClaimOnceBranch<'a, L> {
    claimed: AtomicBool,
    branch: UnsafeCell<&'a mut L>,
}

// SAFETY: `branch` is dereferenced at most once across all threads, gated by
// the unique `false -> true` atomic swap on `claimed`. `L: Send` guarantees
// transferring `&mut L` to the worker lane is sound.
unsafe impl<L: Send> Sync for ClaimOnceBranch<'_, L> {}

impl<L: RunBranch> ClaimOnceBranch<'_, L> {
    #[inline]
    fn run_once(&self) {
        if !self.claimed.swap(true, Ordering::AcqRel) {
            // SAFETY: this thread won the unique `false -> true` transition on
            // `claimed`, so no other thread ever accesses `self.branch`.
            unsafe { (*self.branch.get()).run() };
        }
    }
}

/// Run `left` on a scheduler lane and `right` on the caller, then wait for both.
///
/// Generic over both branch types so branch execution dispatches statically
/// with zero trait-object indirection and zero per-split heap mutex allocation.
///
/// # Panics
///
/// Panics if either branch panicked, or the scope failed for any reason other
/// than shutdown or exhausted admission.
#[inline]
fn join_branches<L: RunBranch, R: RunBranch>(left: &mut L, right: &mut R) {
    let left_branch = ClaimOnceBranch {
        claimed: AtomicBool::new(false),
        branch: UnsafeCell::new(left),
    };
    let left_ref = &left_branch;

    let scope_result = global().scope::<SyncTask, _>(|scope| {
        scope.spawn(move |_| left_ref.run_once())?;
        // Flush before consuming the caller branch so the two branches overlap
        // whenever scheduler admission succeeds. A refused job is run inline
        // by the scope, preserving the every-job-runs contract under pressure.
        scope.flush()?;
        right.run();
        Ok(())
    });

    // `drive` is an infallible terminal API. If shutdown refuses the scope
    // before its body runs, recover the still-unclaimed branch and finish both
    // halves on the caller rather than dropping work or panicking. A branch
    // refused at flush runs on this lane inside the scope instead.
    if let Err(error) = scope_result {
        match error {
            moirai_core::ExecutorError::ShuttingDown
            | moirai_core::ExecutorError::ResourceExhausted(_) => {
                left_branch.run_once();
                right.run();
            }
            error => panic!("moirai global executor: parallel iterator drive: {error}"),
        }
    }
}

/// Split an owned vector source into its logical halves.
///
/// Generic over the element type only, so every pipeline over the same
/// element type shares one copy of the split.
fn split_vec_halves<T>(mut data: Vec<T>) -> (Vec<T>, Vec<T>) {
    let mid = data.len() / 2;
    let right_data = data.split_off(mid);
    (data, right_data)
}

fn move_vec_items_into<T>(source: Vec<T>, target: &mut Vec<T>) {
    target.clear();
    let len = source.len();
    if target.capacity() < len {
        *target = source;
        return;
    }

    // Consuming `source` moves every element without a `Clone` bound and
    // releases its backing allocation while retaining `target`'s capacity.
    // The prior `ManuallyDrop` copy leaked the source buffer.
    target.extend(source);
}

/// Parallel iterator over a vector.
pub struct VecParIter<T> {
    data: Vec<T>,
}

impl<T> VecParIter<T> {
    /// Create a parallel iterator over the given vector.
    pub fn new(data: Vec<T>) -> Self {
        Self { data }
    }

    pub(in crate::parallel) fn into_vec(self) -> Vec<T> {
        self.data
    }
}

impl<T: Send + Sync + 'static> ParallelIterator for VecParIter<T> {
    type Item = T;

    fn seq_items(self) -> Vec<Self::Item> {
        self.into_vec()
    }

    fn seq_iter(self) -> impl Iterator<Item = Self::Item> {
        self.into_vec().into_iter()
    }

    fn seq_try_fold<Acc, B, FoldFn>(self, init: Acc, fold_fn: FoldFn) -> ControlFlow<B, Acc>
    where
        FoldFn: FnMut(Acc, Self::Item) -> ControlFlow<B, Acc>,
    {
        self.into_vec().into_iter().try_fold(init, fold_fn)
    }

    fn drive<C, R>(self, consumer: C) -> R
    where
        C: Consumer<Self::Item, Result = R> + Send + Sync,
        R: Send,
    {
        if self.data.len() <= PARALLEL_DRIVE_THRESHOLD {
            return consumer.consume(self);
        }

        // Zero-copy owned split: transfer the backing buffer to a root guard
        // that only deallocates raw storage after every shard has completed or
        // dropped. Each shard owns a strictly disjoint initialized range and
        // moves/drops its elements directly with zero intermediate Vec copies.
        let mut data = self.data;
        let len = data.len();
        let cap = data.capacity();
        let base = data.as_mut_ptr();
        std::mem::forget(data);
        let _guard = OwnedVecBufferGuard { base, cap };
        let shard = OwnedSliceShard {
            ptr: base,
            len,
            _marker: std::marker::PhantomData,
        };
        shard.drive(consumer)
    }
}

/// Frees the backing storage of a split `Vec<T>` without dropping elements
/// (each disjoint [`OwnedSliceShard`] owns and drops its own element range).
struct OwnedVecBufferGuard<T> {
    base: *mut T,
    cap: usize,
}

impl<T> Drop for OwnedVecBufferGuard<T> {
    fn drop(&mut self) {
        // SAFETY: `base` and `cap` came from a forgotten `Vec<T>`, every
        // child `OwnedSliceShard` has finished or dropped before this root
        // guard drops, and length 0 releases only the allocation (no element
        // double-drop).
        unsafe {
            drop(Vec::from_raw_parts(self.base, 0, self.cap));
        }
    }
}

/// Disjoint initialized slice range moved out of a root `Vec<T>`.
struct OwnedSliceShard<T> {
    ptr: *mut T,
    len: usize,
    _marker: std::marker::PhantomData<T>,
}

// SAFETY: Every `OwnedSliceShard` exclusively owns a disjoint range of elements
// inside the root `Vec<T>` allocation, which outlives all shards via
// `OwnedVecBufferGuard`. Sending a shard therefore transfers ownership of `T`s
// just like sending a `Vec<T>`.
unsafe impl<T: Send> Send for OwnedSliceShard<T> {}
// SAFETY: `OwnedSliceShard` only exposes owned consumption via `self` or
// disjoint splitting via `self`, never shared `&T` access across threads.
unsafe impl<T: Sync> Sync for OwnedSliceShard<T> {}

impl<T> OwnedSliceShard<T> {
    #[inline]
    fn split_at(self, mid: usize) -> (Self, Self) {
        debug_assert!(mid <= self.len);
        let ptr = self.ptr;
        let len = self.len;
        std::mem::forget(self);
        let right_ptr = if std::mem::size_of::<T>() == 0 {
            ptr
        } else {
            // SAFETY: `mid <= len` keeps `right_ptr` inside or one-past the
            // same allocation.
            unsafe { ptr.add(mid) }
        };
        (
            Self {
                ptr,
                len: mid,
                _marker: std::marker::PhantomData,
            },
            Self {
                ptr: right_ptr,
                len: len - mid,
                _marker: std::marker::PhantomData,
            },
        )
    }

    #[inline]
    fn into_vec(self) -> Vec<T> {
        let mut out = Vec::with_capacity(self.len);
        if self.len > 0 {
            if std::mem::size_of::<T>() == 0 {
                for _ in 0..self.len {
                    // SAFETY: ZST element read from valid aligned pointer.
                    out.push(unsafe { std::ptr::read(self.ptr) });
                }
            } else {
                // SAFETY: `self.ptr` owns `self.len` initialized elements, and
                // `out` has capacity for `self.len`. Forgetting `self` below
                // transfers ownership cleanly into `out`.
                unsafe {
                    std::ptr::copy_nonoverlapping(self.ptr, out.as_mut_ptr(), self.len);
                    out.set_len(self.len);
                }
            }
        }
        std::mem::forget(self);
        out
    }
}

impl<T> Drop for OwnedSliceShard<T> {
    fn drop(&mut self) {
        if self.len > 0 {
            // SAFETY: `self` exclusively owns `[ptr, ptr + len)` of initialized `T`s.
            unsafe {
                let slice = std::ptr::slice_from_raw_parts_mut(self.ptr, self.len);
                std::ptr::drop_in_place(slice);
            }
        }
    }
}

struct OwnedSliceShardIter<T> {
    shard: OwnedSliceShard<T>,
    index: usize,
}

impl<T> Iterator for OwnedSliceShardIter<T> {
    type Item = T;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.index >= self.shard.len {
            return None;
        }
        let offset = self.index;
        self.index += 1;
        let item = if std::mem::size_of::<T>() == 0 {
            // SAFETY: ZST element read from valid aligned pointer; `Drop` skips
            // already-read elements.
            unsafe { std::ptr::read(self.shard.ptr) }
        } else {
            // SAFETY: `offset < self.shard.len`; `Drop` skips already-read
            // elements.
            unsafe { std::ptr::read(self.shard.ptr.add(offset)) }
        };
        Some(item)
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let rem = self.shard.len - self.index;
        (rem, Some(rem))
    }
}

impl<T> ExactSizeIterator for OwnedSliceShardIter<T> {}

impl<T> Drop for OwnedSliceShardIter<T> {
    fn drop(&mut self) {
        let remaining = self.shard.len - self.index;
        if remaining > 0 {
            // SAFETY: elements in `[index, len)` have not yet been moved out.
            unsafe {
                let start = if std::mem::size_of::<T>() == 0 {
                    self.shard.ptr
                } else {
                    self.shard.ptr.add(self.index)
                };
                std::ptr::drop_in_place(std::ptr::slice_from_raw_parts_mut(start, remaining));
            }
        }
        self.shard.len = 0;
    }
}

impl<T: Send + Sync + 'static> ParallelIterator for OwnedSliceShard<T> {
    type Item = T;

    fn seq_items(self) -> Vec<Self::Item> {
        self.into_vec()
    }

    fn seq_iter(self) -> impl Iterator<Item = Self::Item> {
        OwnedSliceShardIter {
            shard: self,
            index: 0,
        }
    }

    fn seq_try_fold<Acc, B, FoldFn>(self, init: Acc, fold_fn: FoldFn) -> ControlFlow<B, Acc>
    where
        FoldFn: FnMut(Acc, Self::Item) -> ControlFlow<B, Acc>,
    {
        self.seq_iter().try_fold(init, fold_fn)
    }

    fn drive<C, R>(self, consumer: C) -> R
    where
        C: Consumer<Self::Item, Result = R> + Send + Sync,
        R: Send,
    {
        if self.len <= PARALLEL_DRIVE_THRESHOLD {
            return consumer.consume(self);
        }
        let mid = self.len / 2;
        let (left_shard, right_shard) = self.split_at(mid);
        let (left_consumer, right_consumer) = consumer.split_at(mid);
        drive_split(left_shard, right_shard, left_consumer, right_consumer)
    }
}

impl<T: Send + Sync + 'static> IndexedParallelIterator for VecParIter<T> {
    fn len(&self) -> usize {
        self.data.len()
    }

    fn collect_into_vec(self, target: &mut Vec<Self::Item>) {
        move_vec_items_into(self.data, target);
    }
}

/// Range parallel iterator over integer half-open ranges.
///
/// Floating-point bounds are rejected at compile time by [`RangeStep`]:
///
/// ```compile_fail
/// use moirai_iter::RangeParIter;
///
/// let _ = RangeParIter::new(16_777_216_f32, 16_777_218_f32);
/// ```
pub struct RangeParIter<T> {
    start: T,
    end: T,
}

impl<T: RangeStep> RangeParIter<T> {
    /// Create a parallel iterator over the half-open range `start..end`.
    pub fn new(start: T, end: T) -> Self {
        Self { start, end }
    }
}

impl<T: RangeStep> ParallelIterator for RangeParIter<T> {
    type Item = T;

    fn seq_items(self) -> Vec<Self::Item> {
        T::into_range_iter(self.start, self.end).collect()
    }

    fn seq_iter(self) -> impl Iterator<Item = Self::Item> {
        T::into_range_iter(self.start, self.end)
    }

    fn seq_try_fold<Acc, B, FoldFn>(self, init: Acc, fold_fn: FoldFn) -> ControlFlow<B, Acc>
    where
        FoldFn: FnMut(Acc, Self::Item) -> ControlFlow<B, Acc>,
    {
        T::into_range_iter(self.start, self.end).try_fold(init, fold_fn)
    }

    fn drive<C, R>(self, consumer: C) -> R
    where
        C: Consumer<Self::Item, Result = R> + Send + Sync,
        R: Send,
    {
        if let Some((mid, left_len)) =
            T::split_range(self.start, self.end, PARALLEL_DRIVE_THRESHOLD)
        {
            let (left_consumer, right_consumer) = consumer.split_at(left_len);
            drive_split(
                RangeParIter::new(self.start, mid),
                RangeParIter::new(mid, self.end),
                left_consumer,
                right_consumer,
            )
        } else {
            consumer.consume(self)
        }
    }
}

impl IndexedParallelIterator for RangeParIter<usize> {
    fn len(&self) -> usize {
        self.end.saturating_sub(self.start)
    }

    fn collect_into_vec(self, target: &mut Vec<Self::Item>) {
        target.clear();
        target.extend(self.start..self.end);
    }
}

/// Sequential iterator adapter for compatibility.
pub struct SequentialAdapter<I> {
    iter: I,
}

impl<I> SequentialAdapter<I> {
    pub(super) fn new(iter: I) -> Self {
        Self { iter }
    }
}

impl<I> IntoIterator for SequentialAdapter<I>
where
    I: ParallelIterator,
{
    type Item = I::Item;
    type IntoIter = std::vec::IntoIter<I::Item>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter.seq_items().into_iter()
    }
}

/// Adapter that drives a sequential iterator through the parallel-consumer
/// machinery as a single shard.
pub struct SequentialIterAdapter<I> {
    iter: I,
}

impl<I> SequentialIterAdapter<I> {
    /// Wrap a sequential iterator so the parallel consumers can drive it.
    pub fn new(iter: I) -> Self {
        Self { iter }
    }
}

impl<I> ParallelIterator for SequentialIterAdapter<I>
where
    I: Iterator + Send,
    I::Item: Send + Sync + 'static,
{
    type Item = I::Item;

    fn seq_items(self) -> Vec<Self::Item> {
        self.iter.collect()
    }

    fn seq_try_fold<Acc, B, FoldFn>(self, mut init: Acc, mut fold_fn: FoldFn) -> ControlFlow<B, Acc>
    where
        FoldFn: FnMut(Acc, Self::Item) -> ControlFlow<B, Acc>,
    {
        let mut iter = self.iter;
        for item in iter.by_ref() {
            init = fold_fn(init, item)?;
        }
        ControlFlow::Continue(init)
    }

    fn drive<C, R>(self, consumer: C) -> R
    where
        C: Consumer<Self::Item, Result = R> + Send + Sync,
        R: Send,
    {
        let items: Vec<Self::Item> = self.iter.collect();
        consumer.consume(VecParIter::new(items))
    }
}

impl<I> IndexedParallelIterator for SequentialIterAdapter<I>
where
    I: ExactSizeIterator + Send,
    I::Item: Send + Sync + 'static,
{
    fn len(&self) -> usize {
        self.iter.len()
    }

    fn collect_into_vec(self, target: &mut Vec<Self::Item>) {
        target.clear();
        target.extend(self.iter);
    }
}

impl<T: Send + Sync + 'static> IntoParallelIterator for Vec<T> {
    type Item = T;
    type Iter = VecParIter<T>;

    fn into_par_iter(self) -> Self::Iter {
        VecParIter::new(self)
    }
}

impl IntoParallelIterator for std::ops::Range<usize> {
    type Item = usize;
    type Iter = RangeParIter<usize>;

    fn into_par_iter(self) -> Self::Iter {
        RangeParIter::new(self.start, self.end)
    }
}

impl<T: Send + Sync> ParallelExtend<T> for Vec<T> {
    fn par_extend<I>(&mut self, par_iter: I)
    where
        I: ParallelIterator<Item = T>,
    {
        // Drive through CollectConsumer rather than calling collect::<Vec<_>>(), which
        // would call par_extend again and create infinite mutual recursion.
        par_iter.drive(CollectConsumer::new()).extend_into(self);
    }
}

#[cfg(test)]
mod claim_once_tests {
    use super::{ClaimOnceBranch, RunBranch};
    use std::cell::UnsafeCell;
    use std::panic::{AssertUnwindSafe, catch_unwind};
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    struct CountingBranch {
        runs: usize,
        panic_on_run: bool,
    }

    impl RunBranch for CountingBranch {
        fn run(&mut self) {
            self.runs += 1;
            assert!(!self.panic_on_run, "branch panic");
        }
    }

    #[test]
    fn claim_once_branch_runs_at_most_once_across_threads() {
        let mut branch = CountingBranch {
            runs: 0,
            panic_on_run: false,
        };
        let claim = ClaimOnceBranch {
            claimed: AtomicBool::new(false),
            branch: UnsafeCell::new(&mut branch),
        };
        let started = AtomicUsize::new(0);
        std::thread::scope(|scope| {
            let claim_ref = &claim;
            let started_ref = &started;
            scope.spawn(move || {
                started_ref.fetch_add(1, Ordering::AcqRel);
                claim_ref.run_once();
            });
            while started.load(Ordering::Acquire) == 0 {
                std::thread::yield_now();
            }
            claim.run_once();
        });
        assert_eq!(branch.runs, 1);
    }

    #[test]
    fn claim_once_branch_does_not_rerun_after_panic() {
        let mut branch = CountingBranch {
            runs: 0,
            panic_on_run: true,
        };
        let claim = ClaimOnceBranch {
            claimed: AtomicBool::new(false),
            branch: UnsafeCell::new(&mut branch),
        };
        let first = catch_unwind(AssertUnwindSafe(|| claim.run_once()));
        assert!(first.is_err());
        // Subsequent shutdown-fallback claim must observe `claimed == true` and skip.
        claim.run_once();
        assert_eq!(branch.runs, 1);
    }
}
