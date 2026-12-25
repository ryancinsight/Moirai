//! Compile-time execution policies for data-parallel operations.
//!
//! A policy decides *whether* a data-parallel operation runs in parallel. The
//! types are zero-sized **type-level markers** — the decision is an associated
//! function, so generic code over `P: ExecutionPolicy` monomorphizes to one
//! concrete path with no value passed and no dynamic dispatch:
//!
//! - [`Sequential`] / [`Parallel`] return a constant, so the unused branch is
//!   eliminated entirely at compile time.
//! - [`Adaptive`] parallelizes only at or above [`ADAPTIVE_PARALLEL_THRESHOLD`],
//!   a cheap inlined runtime check that routes per workload size (and thus across
//!   the worker threads only when worthwhile).
//!
//! On a target that cannot start threads, such as `wasm32-unknown-unknown`, every
//! operation runs in line whatever its policy says, [`Parallel`] included.
//!
//! Select a policy by type via the [`ParallelSlice`](crate::ParallelSlice) /
//! [`ParallelSliceMut`](crate::ParallelSliceMut) extension traits
//! (`slice.par_with::<Parallel>()`) or the `*_with::<P>` functions; the `par_*`
//! helpers and `slice.par()` use [`Adaptive`] as the unset default.

/// Element count at or above which [`Adaptive`] chooses parallel execution.
///
/// # This value encodes an assumption about per-element cost
///
/// An element count cannot decide this on its own. Parallel wins once
/// `n * per_element_cost` exceeds the fixed dispatch cost, so the crossover
/// moves with how expensive the body is, and any single count is right for one
/// body weight and wrong for the others.
///
/// Measured on this workstation (best of 30 blocks, `map_reduce`, parallel
/// against the same fold run serially; the dispatch floor is ~11.9 us, which
/// is one task spawned per worker chunk plus the joins):
///
/// ```text
///   body weight                     crossover   parallel/serial at n = 1024
///   one multiply                    ~21K-32K    20.6x worse
///   sqrt + ln_1p                    ~8K          4.1x worse
///   24 chained fused multiply-adds  ~512-1024    0.25x  (parallel wins)
/// ```
///
/// So 1024 is tuned for an expensive body. A caller folding a cheap expression
/// over 1K-16K elements pays 1.3x to 20.6x for the parallel choice, and the
/// earlier claim here — that below this value dispatch overhead "typically
/// exceeds the benefit" — is the opposite of what happens above it for such a
/// body.
///
/// It is left at 1024 deliberately rather than raised: the stack's own heavy
/// consumers (spherical-harmonic mode loops, for one) fold expensive bodies
/// over exactly the 1K-16K range where raising it would serialize them. The
/// two ways out are re-deriving it against a stated body weight, or shrinking
/// the dispatch floor so the choice matters less; both are tracked rather than
/// guessed at here.
///
/// A caller who knows its body is cheap should select [`Sequential`], and one
/// who knows it is expensive should select [`Parallel`]. `Adaptive` is for
/// callers who know neither, and it cannot be right for both.
pub const ADAPTIVE_PARALLEL_THRESHOLD: usize = 1024;

/// Compile-time strategy selector for the data-parallel operations in this crate.
///
/// Implemented by zero-sized marker types; used purely as a type parameter so
/// each operation monomorphizes to a single concrete path.
pub trait ExecutionPolicy: Send + Sync + 'static {
    /// Return `true` if an operation over `len` elements should run in parallel.
    fn parallelize(len: usize) -> bool;

    /// Return `true` if an operation over `len` elements, partitioned into
    /// `chunks` logical chunks, should run in parallel.
    ///
    /// The default preserves policies expressed only in terms of element
    /// count. Policies for chunked operations may override this method when
    /// chunk geometry also determines whether scheduling is worthwhile. An
    /// operator may coalesce logical chunks into fewer scheduled worker tasks.
    #[inline(always)]
    fn parallelize_chunks(len: usize, chunks: usize) -> bool {
        let _ = chunks;
        Self::parallelize(len)
    }

    /// Return `true` if an operation over `len` elements, scheduled as `chunks`
    /// tasks and moving `bytes` in total, should run in parallel.
    ///
    /// The default keeps policies expressed in element and chunk counts. A
    /// policy whose crossover is a quantity of data rather than a count of
    /// elements overrides this: a pass over wide elements, or over an output
    /// beside a wider input, moves more than its element count says (ADR 0059).
    #[inline(always)]
    fn parallelize_work(len: usize, chunks: usize, bytes: usize) -> bool {
        let _ = bytes;
        Self::parallelize_chunks(len, chunks)
    }

    /// Return `true` if a fixed two-branch operation should run in parallel.
    #[inline(always)]
    fn parallelize_pair() -> bool {
        Self::parallelize(2)
    }
}

/// Always run sequentially (single thread, no scheduling).
#[derive(Debug, Clone, Copy, Default)]
pub struct Sequential;

/// Always run in parallel on the shared work-stealing pool, where the target can
/// start threads at all; elsewhere operations run in line.
#[derive(Debug, Clone, Copy, Default)]
pub struct Parallel;

/// Run in parallel only for inputs at or above [`ADAPTIVE_PARALLEL_THRESHOLD`].
#[derive(Debug, Clone, Copy, Default)]
pub struct Adaptive;

impl ExecutionPolicy for Sequential {
    #[inline(always)]
    fn parallelize(_len: usize) -> bool {
        false
    }
}

impl ExecutionPolicy for Parallel {
    #[inline(always)]
    fn parallelize(_len: usize) -> bool {
        true
    }

    #[inline(always)]
    fn parallelize_pair() -> bool {
        true
    }
}

impl ExecutionPolicy for Adaptive {
    #[inline(always)]
    fn parallelize(len: usize) -> bool {
        len >= ADAPTIVE_PARALLEL_THRESHOLD
    }
}

/// Run in parallel only for inputs at or above the custom threshold `N`.
#[derive(Debug, Clone, Copy, Default)]
pub struct AdaptiveWithThreshold<const N: usize>;

impl<const N: usize> ExecutionPolicy for AdaptiveWithThreshold<N> {
    #[inline(always)]
    fn parallelize(len: usize) -> bool {
        len >= N
    }
}

/// Run in parallel only for an operation that moves at least `N` bytes.
///
/// Byte-reporting operators such as
/// [`for_each_unit_task_mut_with`](crate::for_each_unit_task_mut_with) decide
/// through [`ExecutionPolicy::parallelize_work`]. Entry points that report only
/// an element count are treated as moving one byte per element, a lower bound
/// for any element type, so they lean serial rather than over-schedule.
#[derive(Debug, Clone, Copy, Default)]
pub struct WorkBytes<const N: usize>;

impl<const N: usize> ExecutionPolicy for WorkBytes<N> {
    #[inline(always)]
    fn parallelize(len: usize) -> bool {
        len >= N
    }

    #[inline(always)]
    fn parallelize_work(_len: usize, _chunks: usize, bytes: usize) -> bool {
        bytes >= N
    }
}

/// Whether this target can start worker threads.
///
/// `std` cannot spawn on `wasm32-unknown-unknown`, with or without the atomics
/// feature, and other WebAssembly targets need atomics. Creating the shared pool
/// there fails, so no policy may choose it.
///
/// Stable compilers hide the atomics feature from `cfg`, which leaves
/// `wasm32-wasip1-threads` indistinguishable from `wasm32-wasip1`. Both run in
/// line there: that wastes the threads of the first, and the other choice would
/// panic on the second.
const HAS_WORKERS: bool = cfg!(not(target_family = "wasm"))
    || cfg!(all(target_feature = "atomics", not(target_os = "unknown")));

/// The question an operation asks its policy, with the target's limit applied.
///
/// Operators decide through these functions, not through the trait, so that a
/// policy that always answers yes, a caller's own included, still runs in line
/// where there is no worker to run on. `WORKERS` is a constant: the branch and
/// everything behind it are compiled out on a target without threads.
pub(crate) struct Decide<P, const WORKERS: bool = HAS_WORKERS>(core::marker::PhantomData<P>);

impl<P: ExecutionPolicy, const WORKERS: bool> Decide<P, WORKERS> {
    /// [`ExecutionPolicy::parallelize`].
    #[inline(always)]
    pub(crate) fn elements(len: usize) -> bool {
        WORKERS && P::parallelize(len)
    }

    /// [`ExecutionPolicy::parallelize_chunks`].
    #[inline(always)]
    pub(crate) fn chunks(len: usize, chunks: usize) -> bool {
        WORKERS && P::parallelize_chunks(len, chunks)
    }

    /// [`ExecutionPolicy::parallelize_work`].
    #[inline(always)]
    pub(crate) fn work(len: usize, chunks: usize, bytes: usize) -> bool {
        WORKERS && P::parallelize_work(len, chunks, bytes)
    }

    /// [`ExecutionPolicy::parallelize_pair`].
    #[inline(always)]
    pub(crate) fn pair() -> bool {
        WORKERS && P::parallelize_pair()
    }
}

#[cfg(test)]
mod tests {
    use super::{Adaptive, Decide, ExecutionPolicy, HAS_WORKERS, Parallel, Sequential};

    fn answers<P: ExecutionPolicy, const WORKERS: bool>() -> [bool; 4] {
        [
            Decide::<P, WORKERS>::elements(1 << 20),
            Decide::<P, WORKERS>::chunks(1 << 20, 8),
            Decide::<P, WORKERS>::work(1 << 20, 8, 1 << 23),
            Decide::<P, WORKERS>::pair(),
        ]
    }

    #[test]
    fn no_policy_reaches_for_workers_that_cannot_exist() {
        assert_eq!(answers::<Parallel, false>(), [false; 4]);
        assert_eq!(answers::<Adaptive, false>(), [false; 4]);
        assert_eq!(answers::<Parallel, true>(), [true; 4]);
        assert_eq!(answers::<Adaptive, true>(), [true, true, true, false]);
        assert_eq!(answers::<Sequential, true>(), [false; 4]);
    }

    #[test]
    #[cfg(not(target_family = "wasm"))]
    fn this_target_runs_what_its_policy_asks_for() {
        assert_eq!(
            HAS_WORKERS,
            std::thread::Builder::new().spawn(|| ()).is_ok()
        );
    }
}
