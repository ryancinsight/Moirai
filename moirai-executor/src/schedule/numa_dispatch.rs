//! NUMA-aware scoped batch execution over [`ThreadScheduler`].
//!
//! Binds each feeder task to its target accelerator's closest NUMA node via
//! [`themis::bind_current_thread_to`] on platforms that support thread binding
//! (Linux / Windows), restoring the worker's original affinity on exit via
//! [`ScopedAffinityGuard`]. On platforms without affinity support (e.g. macOS)
//! binding is a clean no-op.

use core::marker::PhantomData;

use moirai_core::{
    Priority,
    error::{ExecutorError, ExecutorResult},
};
use themis::{AffinityChange, CpuTopology, NumaNodeId, ThreadAffinity, bind_current_thread_to};

use super::class::SyncTask;
use super::runtime::ThreadScheduler;

/// RAII guard restoring the calling thread's prior CPU affinity on drop.
#[derive(Debug)]
pub struct ScopedAffinityGuard {
    change: Option<AffinityChange>,
    _not_send: PhantomData<*const ()>,
}

impl ScopedAffinityGuard {
    /// Attempt to confine the calling thread to processors belonging to `node`
    /// using an already-detected [`CpuTopology`] snapshot.
    ///
    /// Returns a no-op guard when the host does not support binding or `node`
    /// has no reported processors.
    #[must_use]
    pub fn bind_to_numa_node_in(topology: &CpuTopology, node: NumaNodeId) -> Self {
        let change = (|| {
            let entry = topology.numa_nodes().iter().find(|n| n.id == node)?;
            let target = ThreadAffinity::from_processors(entry.processors.iter().copied()).ok()?;
            bind_current_thread_to(&target).ok()
        })();
        if change.is_some() {
            moirai_core::memory::refresh_thread_locality();
        }
        Self {
            change,
            _not_send: PhantomData,
        }
    }

    /// Attempt to confine the calling thread to processors belonging to `node`.
    ///
    /// Returns a no-op guard when the host does not support binding, topology
    /// detection fails, or `node` has no reported processors.
    #[must_use]
    pub fn bind_to_numa_node(node: NumaNodeId) -> Self {
        match CpuTopology::detect() {
            Some(topology) => Self::bind_to_numa_node_in(&topology, node),
            None => Self {
                change: None,
                _not_send: PhantomData,
            },
        }
    }

    /// Return `true` when thread affinity was actively changed by this guard.
    #[must_use]
    #[inline]
    pub const fn is_bound(&self) -> bool {
        self.change.is_some()
    }
}

impl Drop for ScopedAffinityGuard {
    fn drop(&mut self) {
        if let Some(change) = &self.change {
            let _ = bind_current_thread_to(change.previous());
            moirai_core::memory::refresh_thread_locality();
        }
    }
}

/// A task paired with an optional preferred NUMA node for scoped dispatch.
pub type AffinityTask<'scope> = (Option<NumaNodeId>, Box<dyn FnOnce() + Send + 'scope>);

impl<const BLOCKING_QUEUE_CAPACITY: usize, const SPIN_LIMIT: usize>
    ThreadScheduler<BLOCKING_QUEUE_CAPACITY, SPIN_LIMIT>
{
    /// Execute a batch of `(optional_numa_node, task)` items across this
    /// scheduler's worker pool, binding each task to its preferred NUMA node
    /// for the duration of its execution when supported.
    ///
    /// Zero tasks return immediately; a single task runs inline with zero
    /// scheduler overhead.
    ///
    /// # Errors
    ///
    /// Returns an error if the underlying scoped dispatch is refused (for
    /// example, while shutting down).
    pub fn execute_affinity_batch<'scope>(
        &self,
        mut tasks: Vec<AffinityTask<'scope>>,
    ) -> ExecutorResult<()> {
        if self.is_shutting_down() {
            return Err(ExecutorError::ShuttingDown);
        }
        match tasks.len() {
            0 => Ok(()),
            1 => {
                if let Some((node, task)) = tasks.pop() {
                    let _guard = node.map(ScopedAffinityGuard::bind_to_numa_node);
                    return std::panic::catch_unwind(std::panic::AssertUnwindSafe(task))
                        .map_err(|_| ExecutorError::SpawnFailed(moirai_core::TaskError::Panicked));
                }
                Ok(())
            }
            _ => {
                let topology = tasks
                    .iter()
                    .any(|(node, _)| node.is_some())
                    .then(CpuTopology::detect)
                    .flatten();
                let topology_ref = topology.as_ref();
                self.scope::<SyncTask, _>(Priority::Normal, None, |scope| {
                    for (node, task) in tasks {
                        scope.spawn(move |_lane| {
                            let _guard = match (topology_ref, node) {
                                (Some(topo), Some(n)) => {
                                    Some(ScopedAffinityGuard::bind_to_numa_node_in(topo, n))
                                }
                                _ => None,
                            };
                            task();
                        })?;
                    }
                    Ok(())
                })
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn scoped_affinity_guard_is_graceful_on_all_platforms() {
        let guard = ScopedAffinityGuard::bind_to_numa_node(NumaNodeId::ZERO);
        let _ = guard.is_bound();
        drop(guard);
    }

    #[test]
    fn execute_affinity_batch_runs_inline_and_concurrently() {
        let scheduler: ThreadScheduler = ThreadScheduler::new(2, "numa-test").expect("scheduler");
        let total = AtomicUsize::new(0);

        scheduler.execute_affinity_batch(vec![]).expect("empty");
        assert_eq!(total.load(Ordering::Relaxed), 0);

        scheduler
            .execute_affinity_batch(vec![(
                Some(NumaNodeId::ZERO),
                Box::new(|| {
                    total.fetch_add(1, Ordering::Relaxed);
                }),
            )])
            .expect("single");
        assert_eq!(total.load(Ordering::Relaxed), 1);

        scheduler
            .execute_affinity_batch(vec![
                (
                    Some(NumaNodeId::ZERO),
                    Box::new(|| {
                        total.fetch_add(10, Ordering::Relaxed);
                    }),
                ),
                (
                    None,
                    Box::new(|| {
                        total.fetch_add(100, Ordering::Relaxed);
                    }),
                ),
            ])
            .expect("batch");
        assert_eq!(total.load(Ordering::Relaxed), 111);
    }

    #[test]
    fn execute_affinity_batch_catches_single_task_panic() {
        let scheduler: ThreadScheduler = ThreadScheduler::new(2, "numa-panic").expect("scheduler");
        let err = scheduler
            .execute_affinity_batch(vec![(
                None,
                Box::new(|| {
                    panic!("single-task boom");
                }),
            )])
            .expect_err("single-task panic must return Err");
        assert!(matches!(
            err,
            ExecutorError::SpawnFailed(moirai_core::TaskError::Panicked)
        ));
    }
}
