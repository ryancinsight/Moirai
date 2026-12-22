//! Task lifecycle operations on the runtime's existing executor.

use std::time::Duration;

use moirai_core::{
    TaskId,
    error::ExecutorResult,
    executor::{TaskManager, TaskStats, TaskStatus},
};

use super::Moirai;

/// Cancel and observe tasks spawned through this runtime.
///
/// Every method delegates to the runtime's executor: queued work skips its
/// body, async work is cancelled at its next poll boundary without help from
/// its event source, and running synchronous or blocking closures finish.
impl TaskManager for Moirai {
    fn cancel_task(&self, id: TaskId) -> ExecutorResult<()> {
        self.executor.cancel_task(id)
    }

    fn task_status(&self, id: TaskId) -> Option<TaskStatus> {
        self.executor.task_status(id)
    }

    fn wait_for_task(
        &self,
        id: TaskId,
        timeout: Option<Duration>,
    ) -> impl Future<Output = ExecutorResult<()>> + Send {
        self.executor.wait_for_task(id, timeout)
    }

    fn task_stats(&self, id: TaskId) -> Option<TaskStats> {
        self.executor.task_stats(id)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, reason = "test scope")]
mod tests {
    use std::{
        future::Future,
        pin::Pin,
        sync::{
            Arc, Mutex,
            atomic::{AtomicUsize, Ordering},
            mpsc,
        },
        task::{Context, Poll, Waker},
        time::Duration,
    };

    // Through the facade's own re-exports, so a caller needs no
    // `moirai-core` dependency to read a task's status.
    use crate::{Moirai, TaskError, TaskManager, TaskStatus};

    struct Parked {
        entered: Option<mpsc::SyncSender<()>>,
        waker: Arc<Mutex<Option<Waker>>>,
        drops: Arc<AtomicUsize>,
    }

    impl Future for Parked {
        type Output = usize;

        fn poll(mut self: Pin<&mut Self>, context: &mut Context<'_>) -> Poll<usize> {
            *self.waker.lock().unwrap() = Some(context.waker().clone());
            if let Some(entered) = self.entered.take() {
                entered.send(()).expect("park observer remains connected");
            }
            Poll::Pending
        }
    }

    impl Drop for Parked {
        fn drop(&mut self) {
            self.drops.fetch_add(1, Ordering::AcqRel);
        }
    }

    fn parked(runtime: &Moirai) -> (crate::TaskHandle<usize>, Arc<AtomicUsize>, Option<Waker>) {
        let (entered, entered_receiver) = mpsc::sync_channel(1);
        let waker = Arc::new(Mutex::new(None));
        let drops = Arc::new(AtomicUsize::new(0));
        let handle = runtime.spawn_async(Parked {
            entered: Some(entered),
            waker: Arc::clone(&waker),
            drops: Arc::clone(&drops),
        });
        entered_receiver
            .recv_timeout(Duration::from_secs(5))
            .expect("future parks before the deadline");
        let retained = waker.lock().unwrap().take();
        (handle, drops, retained)
    }

    #[test]
    fn runtime_cancels_parked_async_task() {
        let runtime = Moirai::builder().worker_threads(1).build().unwrap();
        let (handle, drops, event_source) = parked(&runtime);
        let id = handle.id();
        assert_eq!(runtime.task_status(id), Some(TaskStatus::Running));

        runtime.cancel_task(id).unwrap();

        assert_eq!(handle.join(), Some(Err(TaskError::Cancelled)));
        assert_eq!(runtime.task_status(id), Some(TaskStatus::Cancelled));
        assert!(runtime.task_stats(id).is_some());
        assert_eq!(drops.load(Ordering::Acquire), 1);
        drop(event_source);
        runtime.shutdown();
    }

    #[test]
    fn runtime_shutdown_settles_parked_async_task() {
        let runtime = Moirai::builder().worker_threads(1).build().unwrap();
        let (handle, drops, event_source) = parked(&runtime);

        runtime.shutdown();

        assert!(handle.is_finished());
        assert_eq!(handle.join(), Some(Err(TaskError::Cancelled)));
        assert_eq!(drops.load(Ordering::Acquire), 1);
        drop(event_source);
    }
}
