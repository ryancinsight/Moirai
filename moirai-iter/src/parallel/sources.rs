use super::{
    CollectConsumer, Consumer, IndexedParallelIterator, IntoParallelIterator, ParallelExtend,
    ParallelIterator,
};
use moirai_executor::{SyncTask, global};
use std::ops::ControlFlow;
use std::sync::Mutex;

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
/// Only the claim-once branch state and the combine are generic over the
/// pipeline. The scope, the lane hand-off, the lock that lets the shutdown
/// fallback reclaim the left branch, and the fallback itself live in
/// [`join_branches`], which is generated once for every iterator and consumer.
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

/// Run `left` on a scheduler lane and `right` on the caller, then wait for both.
///
/// Non-generic, so the scope, flush and shutdown fallback exist once for every
/// iterator and consumer pair. Each branch claims its input once, so a second
/// run after it already ran is a no-op.
///
/// # Panics
///
/// Panics if either branch panicked, or the scope failed for any reason other
/// than shutdown or exhausted admission.
fn join_branches(left: &mut dyn RunBranch, right: &mut dyn RunBranch) {
    // The left branch is reachable from the scheduler lane and, after a
    // refused scope, from the caller, so it sits behind one lock. The lane and
    // the fallback never overlap: the fallback runs only after the scope
    // returned, and the scope waits for every job it admitted.
    let left = Mutex::new(left);
    let run_left = || {
        left.lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .run();
    };
    let run_left = &run_left;

    let scope_result = global().scope::<SyncTask, _>(|scope| {
        scope.spawn(move |_| run_left())?;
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
                run_left();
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
        // At or below the dispatch threshold a shard is consumed in one
        // sequential pass. The superseded shape kept splitting to
        // single-element shards, which bought no parallelism below the
        // threshold — the scheduler is only engaged above it — and cost one
        // consumer split and one combine per element.
        if self.data.len() <= PARALLEL_DRIVE_THRESHOLD {
            return consumer.consume(self);
        }

        // Owned elements have no safe zero-copy split: handing a shard its own
        // range of a `Vec<T>` without moving the elements needs either raw
        // pointer reads or an `Option` slot per element, and `Option<T>` is only
        // niche-packed when `T` has a spare value — for a plain scalar it
        // doubles the buffer and adds a write per element read back out, which
        // measured worse than the copy it replaced. Splitting therefore still
        // copies, but only down to the threshold, so copy traffic is
        // proportional to `log(len / threshold)` levels rather than `log(len)`.
        let (left_data, right_data) = split_vec_halves(self.data);
        let (left_consumer, right_consumer) = consumer.split_at(left_data.len());

        drive_split(
            VecParIter::new(left_data),
            VecParIter::new(right_data),
            left_consumer,
            right_consumer,
        )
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
        self.extend(par_iter.drive(CollectConsumer::new()));
    }
}
