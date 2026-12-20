use crate::Moirai;
use moirai_core::task::TaskHandle;
use std::future::Future;

/// Global runtime instance for convenience.
static GLOBAL_RUNTIME: std::sync::OnceLock<Moirai> = std::sync::OnceLock::new();

/// Initialize the global runtime and its Melinoe partition bridge.
///
/// Call this during application startup before code invokes
/// `melinoe::sync::partition_*` directly. The operation is idempotent and
/// refreshes the process-global bridge if a test or integration cleared it.
pub fn initialize() {
    moirai_executor::initialize();
}

/// Get or initialize the global Moirai runtime.
///
/// This provides a convenient way to access a shared runtime instance
/// without having to pass it around explicitly. Because the executor is shared
/// process-wide with `moirai-parallel` and the Melinoe bridge, calling
/// [`Moirai::shutdown`] or [`Moirai::shutdown_timeout`] on the global handle is
/// a no-op.
///
/// # Panics
///
/// Panics if the global runtime fails to initialize, which should not happen
/// under normal circumstances unless there are severe system resource constraints.
pub fn global() -> &'static Moirai {
    // Wrap the SAME shared executor that `moirai-parallel` schedules data-parallel
    // work on, so async tasks (spawn_async/block_on) and parallel work run on one
    // unified hybrid scheduler — a parallel worker can drive async work in-process.
    GLOBAL_RUNTIME.get_or_init(|| Moirai {
        executor: moirai_executor::shared(),
    })
}

pub(crate) fn is_global_executor(
    executor: &std::sync::Arc<moirai_executor::HybridExecutor>,
) -> bool {
    GLOBAL_RUNTIME
        .get()
        .is_some_and(|global| std::sync::Arc::ptr_eq(&global.executor, executor))
}

/// Spawn an async task on the global runtime.
pub fn spawn_async<F>(future: F) -> TaskHandle<F::Output>
where
    F: Future + Send + 'static,
    F::Output: Send + 'static,
{
    global().spawn_async(future)
}

/// Spawn a parallel task on the global runtime.
pub fn spawn_fn<F, R>(func: F) -> TaskHandle<R>
where
    F: FnOnce() -> R + Send + 'static,
    R: Send + 'static,
{
    global().spawn_fn(func)
}

/// Block on a future using the global runtime.
pub fn block_on<F>(future: F) -> F::Output
where
    F: Future,
{
    global().block_on(future)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn global_shutdown_is_noop_while_owned_runtime_shuts_down() {
        assert_eq!(
            std::mem::size_of::<Moirai>(),
            std::mem::size_of::<std::sync::Arc<moirai_executor::HybridExecutor>>()
        );
        let rt = global();
        rt.shutdown();
        rt.shutdown_timeout(Duration::from_millis(1));
        assert!(!rt.is_shutting_down());
        assert_eq!(spawn_fn(|| 42usize).join(), Some(Ok(42)));

        let mut data = vec![1u32; 16];
        crate::for_each_mut_with::<crate::Parallel, _, _>(&mut data, |x| *x += 1);
        assert!(data.iter().all(|&x| x == 2));

        let owned = Moirai::new().expect("owned runtime");
        owned.shutdown();
        assert!(owned.is_shutting_down());
    }
}
