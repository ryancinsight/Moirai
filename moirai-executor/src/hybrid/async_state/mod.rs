//! Async future state machine.
//!
//! `AsyncFutureState` drives one `Future` to completion across the hybrid
//! scheduler's worker threads. It is shared as an `Arc` (it is its own `Waker`),
//! so a `Future` — which is `!Sync` to poll — is held in `UnsafeCell`s reachable
//! from every clone. A single `AtomicU8` `state` makes the concurrent access to
//! those cells sound.
//!
//! # State machine
//!
//! ```text
//! IDLE ──schedule──▶ QUEUED ──poll claims──▶ POLLING ──Pending, no wake──▶ IDLE
//!                       │                      │  │
//!     rejected wake ────┴──▶ COMPLETED        │  └── Ready / panic / cancel ─▶ COMPLETED
//!     shutdown on wake ─────────▶ COMPLETED   └── wake during poll ─▶ NOTIFIED
//!     spawn rejection ──────────▶ IDLE               (inline repoll or reschedule)
//! ```
//!
//! # Exclusivity invariant
//!
//! The `QUEUED → POLLING` compare-exchange in `AsyncFutureState::poll` has
//! exactly one winner; the loser returns without touching anything. That winner
//! is the **poll owner**. A second exclusive role exists only when that queue
//! admission is rejected: the caller that won `IDLE → QUEUED`, or transferred
//! `NOTIFIED → QUEUED`, remains the **rejected-queue completion owner** because
//! no scheduler job was admitted. While either role accesses `future`,
//! `lifecycle`, `result_sender`, or `future_present`, concurrent wakers only
//! load/CAS `state`; `QUEUED` and `POLLING` both prevent them from becoming an
//! accessor. Every `UnsafeCell` dereference is therefore single-threaded despite
//! the shared `Arc`. A concurrent `POLLING → NOTIFIED` transition may occur
//! while the poll owner's `&mut` future borrow is live because it transfers no
//! cell-access permission. That borrow is dropped before any transition that
//! does transfer permission to a successor poll or rejected-queue completion
//! owner, so neither can observe it.
//!
//! A wake arriving mid-poll CASes `POLLING → NOTIFIED` rather than enqueuing, so
//! it is never lost: the poll owner re-polls inline (bounded by
//! `ASYNC_INLINE_REPOLL_LIMIT`) or reschedules. If that bounded reschedule is
//! rejected by a full queue, the task completes with `ResourceExhausted`
//! instead of recursively re-polling itself on the waking thread. Cross-task
//! inline polls are independently bounded by `ASYNC_INLINE_POLL_DEPTH_LIMIT`;
//! a saturated nested wake completes with the same typed error instead of
//! growing the caller's stack. The future is dropped once, by the
//! `future_present` flag: either the poll owner or rejected-queue completion
//! owner drops it on completion, and `Drop` (reached only after the last `Arc`,
//! whose refcount release/acquire orders the owner's write before the
//! destructor's read) skips an already-dropped future.
//!
//! # Enqueue obligation (wakes survive admission rejection)
//!
//! The `IDLE → QUEUED` winner owns exactly one *enqueue obligation*. A successful
//! admission transfers it to the queued job, whose poll claims `POLLING`. A
//! rejected admission leaves it with the caller, which must either poll inline
//! or complete the task; dropping that obligation would strand `QUEUED` with no
//! job and make every later wake short-circuit as "already scheduled".
//! `schedule_wake` therefore polls inline after the first rejected admission
//! when the thread-local depth budget is available. A nested rejection past that
//! budget exits `QUEUED` through `complete_resource_exhausted` as typed task
//! exhaustion. Only scheduler
//! shutdown — after which no job of any kind can ever be admitted or run —
//! releases the obligation, by completing the task as cancelled
//! (`complete_cancelled`): the wake can never be honored, and a task left idle
//! would leave its waiters pending until the last waker clone drops.
//! The spawn-time `schedule` instead propagates admission failure to the
//! spawner (the spawn-backpressure contract) after reverting `QUEUED → IDLE`,
//! which is race-free there because only a published cancellation can wake
//! the task before its first admission (see `schedule`).
//!
//! # Executor ownership (ADR 0084)
//!
//! A handle-bearing task is retained by the executor from admission until
//! settlement finishes: one strong reference, published in the retention cell
//! beside the task's registry slot (`registry::retained`), with no
//! process-wide table or lock. Cancellation publishes the registry flag and
//! then wakes the task through that cell, so the poll owner observes it at
//! the next poll boundary and alone destroys the future. Shutdown closes
//! admission, mints a waker from every resident cell, cancels and wakes each
//! with no lock held, and only then drains the scheduler, so no event source
//! has to wake a parked task for it to settle. Settlement drops the future
//! under an unwind guard, publishes the result before running lifecycle
//! waiters, destroys caught panic payloads, and releases the retention last.
//! Detached futures carry no handle and are not retained.
//!
//! # Code shape
//!
//! Only what touches the future or its output compiles per future type: the
//! state's allocation, the poll loop, dropping the future, and publishing its
//! result. The phase transitions, wake and enqueue bookkeeping, lifecycle
//! consumption, and retention release live on the task's `AsyncHeader`, and
//! every poll job is one job type that reaches its task through the task's
//! type-erased table (`registry::retained`).

mod admission;
mod completion;
mod future_state;
mod inline_poll;
mod lifecycle;
mod phase;
mod polling;
mod tasks;
#[cfg(test)]
mod tests;
mod waker;

pub(crate) use future_state::AsyncFutureState;
pub(crate) use tasks::AsyncTasks;
#[cfg(test)]
pub(crate) use tasks::CLOSE_AFTER_PUBLISH;
