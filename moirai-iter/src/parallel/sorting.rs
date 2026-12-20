//! Parallel slice sorting implementation.

use moirai_core::error::ExecutorError;
use moirai_executor::{HybridExecutor, SyncTask, global};
use std::mem::MaybeUninit;

/// Extension trait for parallel slice sorting.
pub trait ParallelSliceMut<T: Send> {
    /// Sorts the slice in parallel (stable).
    fn par_sort(&mut self)
    where
        T: Ord;

    /// Sorts the slice in parallel with a comparator (stable).
    fn par_sort_by<F>(&mut self, compare: F)
    where
        F: Fn(&T, &T) -> std::cmp::Ordering + Sync + Send;

    /// Sorts the slice in parallel with a key extraction function (stable).
    fn par_sort_by_key<K, F>(&mut self, f: F)
    where
        F: Fn(&T) -> K + Sync + Send,
        K: Ord + Send;

    /// Sorts the slice in parallel (unstable).
    fn par_sort_unstable(&mut self)
    where
        T: Ord;

    /// Sorts the slice in parallel with a comparator (unstable).
    fn par_sort_unstable_by<F>(&mut self, compare: F)
    where
        F: Fn(&T, &T) -> std::cmp::Ordering + Sync + Send;

    /// Sorts the slice in parallel with a key extraction function (unstable).
    fn par_sort_unstable_by_key<K, F>(&mut self, f: F)
    where
        F: Fn(&T) -> K + Sync + Send,
        K: Ord + Send;
}

impl<T: Send> ParallelSliceMut<T> for [T] {
    fn par_sort(&mut self)
    where
        T: Ord,
    {
        self.par_sort_by(T::cmp);
    }

    fn par_sort_by<F>(&mut self, compare: F)
    where
        F: Fn(&T, &T) -> std::cmp::Ordering + Sync + Send,
    {
        let executor = global();
        let grain = fork_grain(executor, self.len(), STABLE_SEQUENTIAL_THRESHOLD);
        par_merge_sort_impl(executor, self, &compare, grain);
    }

    fn par_sort_by_key<K, F>(&mut self, f: F)
    where
        F: Fn(&T) -> K + Sync + Send,
        K: Ord + Send,
    {
        self.par_sort_by(move |a, b| f(a).cmp(&f(b)));
    }

    fn par_sort_unstable(&mut self)
    where
        T: Ord,
    {
        self.par_sort_unstable_by(T::cmp);
    }

    fn par_sort_unstable_by<F>(&mut self, compare: F)
    where
        F: Fn(&T, &T) -> std::cmp::Ordering + Sync + Send,
    {
        let executor = global();
        let grain = fork_grain(executor, self.len(), UNSTABLE_SEQUENTIAL_THRESHOLD);
        par_sort_unstable_by_impl(executor, self, &compare, grain);
    }

    fn par_sort_unstable_by_key<K, F>(&mut self, f: F)
    where
        F: Fn(&T) -> K + Sync + Send,
        K: Ord + Send,
    {
        self.par_sort_unstable_by(move |a, b| f(a).cmp(&f(b)));
    }
}

// Sequential thresholds keep worker dispatch on inputs large enough to amortize
// task scheduling and merge/partition overhead.
const STABLE_SEQUENTIAL_THRESHOLD: usize = 2048;
const UNSTABLE_SEQUENTIAL_THRESHOLD: usize = 16_384;

/// Segments per worker the recursion aims for before it stops forking.
///
/// The thresholds above are an absolute floor, not a granularity policy: on a
/// large input they leave a leaf count proportional to `len`, and every leaf
/// costs a scope — measurably more than the sort work it enables once the leaf
/// is small relative to the machine. Oversubscribing the workers by this factor
/// keeps enough independent segments for stealing to balance an uneven split
/// (a straggler delays the phase by at most one segment) while making the fork
/// count a function of machine width rather than input size.
const SEGMENTS_PER_WORKER: usize = 8;

/// Smallest sub-slice still worth handing to another lane.
fn fork_grain(executor: &HybridExecutor, len: usize, sequential_threshold: usize) -> usize {
    let workers = executor.config().worker_threads.max(1);
    sequential_threshold.max(len.div_ceil(workers.saturating_mul(SEGMENTS_PER_WORKER)))
}

fn median3<T, F>(v: &[T], a: usize, b: usize, c: usize, compare: &F) -> usize
where
    F: Fn(&T, &T) -> std::cmp::Ordering,
{
    let (a, b) = if compare(&v[a], &v[b]) == std::cmp::Ordering::Greater {
        (b, a)
    } else {
        (a, b)
    };
    if compare(&v[b], &v[c]) == std::cmp::Ordering::Greater {
        if compare(&v[a], &v[c]) == std::cmp::Ordering::Greater {
            a
        } else {
            c
        }
    } else {
        b
    }
}

fn choose_pivot<T, F>(v: &[T], compare: &F) -> usize
where
    F: Fn(&T, &T) -> std::cmp::Ordering,
{
    let len = v.len();
    if len >= 40 {
        let step = len / 8;
        let m0 = median3(v, 0, step, step * 2, compare);
        let m1 = median3(v, step * 3, step * 4, step * 5, compare);
        let m2 = median3(v, step * 6, step * 7, len - 1, compare);
        median3(v, m0, m1, m2, compare)
    } else if len >= 3 {
        median3(v, 0, len / 2, len - 1, compare)
    } else {
        0
    }
}

fn introsort_depth_limit(len: usize) -> u32 {
    if len <= 1 {
        0
    } else {
        2 * (usize::BITS - len.leading_zeros())
    }
}

fn partition<T, F>(v: &mut [T], compare: &F) -> usize
where
    F: Fn(&T, &T) -> std::cmp::Ordering,
{
    let len = v.len();
    if len <= 1 {
        return 0;
    }

    let pivot_idx = choose_pivot(v, compare);
    v.swap(0, pivot_idx);

    let mut i = 1;
    let mut j = len - 1;

    loop {
        while i < len && compare(&v[i], &v[0]) == std::cmp::Ordering::Less {
            i += 1;
        }
        while j > 0 && compare(&v[j], &v[0]) == std::cmp::Ordering::Greater {
            j -= 1;
        }
        if i >= j {
            break;
        }
        v.swap(i, j);
        i += 1;
        j -= 1;
    }
    v.swap(0, j);
    j
}

/// Sort both halves concurrently: one on a scheduler lane, the other on the
/// caller's.
///
/// The scheduler's scope is the fork-join primitive here rather than a plain
/// thread pool because a worker that waits inside a scope *runs queued work*
/// instead of parking (ADR-019). A pool without that property starves the
/// moment recursion blocks every worker on a half that is still queued, which
/// is what the deleted fork budget existed to prevent — at the cost of capping
/// the whole work tree at the pool's width. Scoped jobs also borrow, so the
/// halves cross the lane boundary as ordinary `&mut [T]` rather than as raw
/// pointers laundered through a `'static` bound.
///
/// Each half is captured by unique borrow, never moved, so a job the scheduler
/// refuses can still be run here: on refusal neither half has been touched.
///
/// The executor is a parameter rather than `global()` so the refusal path can
/// be exercised against a shut-down executor in tests.
///
/// # Panics
///
/// Panics if the scheduled half panicked, propagating the failure on the
/// caller's thread as rayon does.
fn fork_join_halves<T, S>(executor: &HybridExecutor, left: &mut [T], right: &mut [T], sort: S)
where
    T: Send,
    S: Fn(&mut [T]) + Copy + Send + Sync,
{
    // The job below *reborrows* its half rather than moving it: passing a
    // `&mut` where a `&mut` is expected is an implicit reborrow, so the borrow
    // ends when the scope joins and both bindings are usable again afterwards.
    // That is what lets the refusal arm run a half the scheduler never ran.
    let forked = executor.scope::<SyncTask, _>(|scope| {
        scope.spawn(|_| sort(left))?;
        // Enter the scheduler before the caller takes its own half, so the two
        // halves overlap instead of running back to back.
        scope.flush()?;
        sort(right);
        Ok(())
    });

    match forked {
        Ok(()) => {}
        // The scheduler refused the job and dropped it unexecuted, so `flush`
        // returned before the caller's half started: neither half has run and
        // both are still owned here. `ShuttingDown` and a full admission queue
        // are the two ways that happens; running the work on the caller is the
        // same answer `for_each_indexed` gives a rejected chunk.
        Err(ExecutorError::ShuttingDown | ExecutorError::ResourceExhausted(_)) => {
            sort(left);
            sort(right);
        }
        Err(error) => panic!("invariant: scheduled sort half failed ({error})"),
    }
}

fn par_sort_unstable_by_impl<T, F>(
    executor: &HybridExecutor,
    slice: &mut [T],
    compare: &F,
    grain: usize,
) where
    T: Send,
    F: Fn(&T, &T) -> std::cmp::Ordering + Sync + Send,
{
    par_sort_unstable_bounded(
        executor,
        slice,
        compare,
        grain,
        introsort_depth_limit(slice.len()),
    );
}

fn par_sort_unstable_bounded<T, F>(
    executor: &HybridExecutor,
    mut slice: &mut [T],
    compare: &F,
    grain: usize,
    mut limit: u32,
) where
    T: Send,
    F: Fn(&T, &T) -> std::cmp::Ordering + Sync + Send,
{
    while slice.len() > grain {
        if limit == 0 {
            slice.sort_unstable_by(compare);
            return;
        }
        limit -= 1;

        let pivot_idx = partition(slice, compare);
        let (left, rest) = slice.split_at_mut(pivot_idx);
        let right = rest.split_first_mut().map_or(&mut [][..], |(_, tail)| tail);
        let (small, large) = if left.len() <= right.len() {
            (left, right)
        } else {
            (right, left)
        };
        if small.len() <= grain {
            small.sort_unstable_by(compare);
            slice = large;
            continue;
        }

        fork_join_halves(executor, small, large, |half| {
            par_sort_unstable_bounded(executor, half, compare, grain, limit);
        });
        return;
    }
    slice.sort_unstable_by(compare);
}

fn par_merge_sort_impl<T, F>(executor: &HybridExecutor, slice: &mut [T], compare: &F, grain: usize)
where
    T: Send,
    F: Fn(&T, &T) -> std::cmp::Ordering + Sync + Send,
{
    let len = slice.len();
    if len <= grain {
        slice.sort_by(compare);
        return;
    }

    let mid = len / 2;
    {
        let (left, right) = slice.split_at_mut(mid);
        fork_join_halves(executor, left, right, |half| {
            par_merge_sort_impl(executor, half, compare, grain);
        });
    }

    merge(slice, mid, compare);
}

/// Restores the slice on an early exit from [`merge`].
///
/// Every access to the slice goes through `base`, the one raw pointer derived
/// from the caller's `&mut [T]`, and every access to the buffered left run goes
/// through `left`, derived once from the buffer's allocation. Re-deriving a
/// pointer from the `&mut` per element would retag it uniquely each time and
/// invalidate the pointer the previous element used.
struct MergeGuard<T> {
    base: *mut T,
    left: *const T,
    /// Owns the allocation `left` points into; its elements are moved-from
    /// copies, so it is never dropped element-wise.
    _left_storage: Vec<MaybeUninit<T>>,
    i: usize,
    j: usize,
    k: usize,
    mid: usize,
}

impl<T> Drop for MergeGuard<T> {
    fn drop(&mut self) {
        let remaining = self.mid - self.i;
        if remaining > 0 {
            // SAFETY: drop runs only when merge bailed early with unconsumed
            // left elements; the source range `i..mid` lies inside the
            // buffered run and the destination `k..k + remaining` (which ends
            // at `j`) was vacated by the consumed prefix, so the ranges are
            // disjoint and both in bounds.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    self.left.add(self.i),
                    self.base.add(self.k),
                    remaining,
                );
            }
        }
    }
}

fn merge<T, F>(slice: &mut [T], mid: usize, compare: &F)
where
    T: Send,
    F: Fn(&T, &T) -> std::cmp::Ordering,
{
    let len = slice.len();
    if len <= 1 || mid == 0 || mid >= len {
        return;
    }

    let base = slice.as_mut_ptr();
    let mut left_vec: Vec<MaybeUninit<T>> = Vec::with_capacity(mid);
    let left = left_vec.as_mut_ptr().cast::<T>();
    // SAFETY: capacity mid was just reserved; copying mid initialized
    // elements from the slice's left half makes them initialized owners, so
    // set_len is honest and no value is duplicated (the slice side of these
    // slots is logically moved out and never dropped twice — merge writes
    // every slot before any later drop).
    unsafe {
        std::ptr::copy_nonoverlapping(base.cast_const(), left, mid);
        left_vec.set_len(mid);
    }

    let mut guard = MergeGuard {
        base,
        left: left.cast_const(),
        _left_storage: left_vec,
        i: 0,
        j: mid,
        k: 0,
        mid,
    };

    while guard.i < guard.mid && guard.j < len {
        // SAFETY: i < mid bounds the left index and the buffer holds mid
        // initialized values per the copy above; j < len bounds the right
        // index inside the slice `base` addresses. Both references end with
        // the comparison, before any write below.
        let (left_val, right_val) =
            unsafe { (&*guard.left.add(guard.i), &*guard.base.add(guard.j)) };

        if compare(left_val, right_val) == std::cmp::Ordering::Greater {
            // SAFETY: j < len and k <= j hold during the right-run advance,
            // so forward `copy` handles the overlap correctly and both
            // indices stay in bounds.
            unsafe {
                std::ptr::copy(guard.base.add(guard.j), guard.base.add(guard.k), 1);
            }
            guard.j += 1;
        } else {
            // SAFETY: i < mid bounds the source; k <= i + (j - mid) keeps the
            // destination at or behind consumed positions, disjoint from the
            // buffered left run, and within slice bounds.
            unsafe {
                std::ptr::copy_nonoverlapping(guard.left.add(guard.i), guard.base.add(guard.k), 1);
            }
            guard.i += 1;
        }
        guard.k += 1;
    }
}

#[cfg(test)]
mod tests;
