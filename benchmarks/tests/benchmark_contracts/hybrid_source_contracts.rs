#[test]
fn async_public_handle_path_uses_inline_future_state() {
    let source = read_benchmark("../moirai-executor/src/hybrid/mod.rs");

    for required in [
        "struct AsyncFutureState<S, F, L = OwnedStateLease>",
        "future: UnsafeCell<MaybeUninit<F>>",
        "lifecycle: UnsafeCell<AsyncLifecycle<L>>",
        "result_sender: UnsafeCell<Option<TaskResultSender<F::Output>>>",
        "future_present: UnsafeCell<bool>",
        "L: StateLease",
        "Pin::new_unchecked",
        "ASYNC_NOTIFIED",
        "ASYNC_INLINE_REPOLL_LIMIT",
        "finish_pending_poll",
        "fn take_result_sender(&self) -> Option<TaskResultSender<F::Output>>",
        "fn schedule_wake(self: &Arc<Self>)",
        "self.schedule_wake();",
        "impl<S, F, L> Wake for AsyncFutureState<S, F, L>",
        "self.register_scheduled_task(Priority::Normal)?",
    ] {
        assert!(
            source.contains(required),
            "async public-handle state must retain {required}"
        );
    }

    for prohibited in [
        "Box::pin",
        "Pin<Box",
        "dyn Future<Output",
        "struct AsyncFutureWaker",
        "result_sender: Mutex<Option<TaskResultSender",
        "future_present: AtomicBool",
        "fn future_is_present(&self) -> bool",
        "if !self.future_is_present()",
    ] {
        assert!(
            !source.contains(prohibited),
            "async public-handle state must not reintroduce {prohibited}"
        );
    }

    let async_state_start = source
        .find("pub(crate) struct AsyncFutureState<S, F, L = OwnedStateLease>")
        .expect("async future state must remain present");
    let async_state = &source[async_state_start..];
    let async_state_end = async_state
        .find("\n}\n\n// SAFETY: `state` serializes")
        .expect("async future state must retain its safety contract");
    let async_state = &async_state[..async_state_end];
    let header_start = async_state
        .find("pub(crate) struct AsyncHeader<S, L: StateLease>")
        .expect("async task header must remain present");
    let (future_state, header) = async_state.split_at(header_start);
    assert!(
        future_state.contains("    pub(super) header: AsyncHeader<S, L>,\n}\n"),
        "the header, which owns the scheduler, must remain the last field"
    );
    let lifecycle_field = header
        .find("lifecycle: UnsafeCell<AsyncLifecycle<L>>")
        .expect("async lifecycle field must remain present");
    let scheduler_field = header
        .find("scheduler: S,")
        .expect("async scheduler field must remain present");
    assert!(
        lifecycle_field < scheduler_field,
        "async lifecycle must drop before its scheduler-owned storage"
    );
    assert!(
        header.trim_end().ends_with("pub(super) scheduler: S,"),
        "the scheduler must remain the header's last field"
    );
}

#[test]
fn public_handle_metrics_reuse_lifecycle_duration() {
    let source = read_benchmark("../moirai-executor/src/hybrid/mod.rs");

    for required in [
        ".schedule::<C, _>(priority, locality_hint, move |worker_id|",
        "let completion = running.finish(panic.is_some());",
        "settle_spawned(body, outcome, panic, completion);",
        "fn settle_spawned(",
        "metrics.record_task_completed(completion.duration());",
        "self.header.metrics.record_task_completed(execution_time);",
        "TaskCompletion::duration",
    ] {
        assert!(
            source.contains(required),
            "public handle completion must retain lifecycle duration reuse through {required}"
        );
    }

    for prohibited in ["let started_at = Instant::now()", "started_at.elapsed()"] {
        assert!(
            !source.contains(prohibited),
            "public handle completion must not reintroduce duplicate timing through {prohibited}"
        );
    }
}

#[test]
fn public_handle_paths_retain_panic_containment() {
    let source = read_benchmark("../moirai-executor/src/hybrid/mod.rs");

    for required in [
        "let panic = catch_unwind(AssertUnwindSafe(|| body.run())).err();",
        "self.spawn_result::<SyncTask, _>(priority, locality_hint, move || task.execute())",
        "&mut Spawned::new(func, result_sender),",
        "let panic = catch_unwind(AssertUnwindSafe(|| body.discard())).err();",
        "Outcome::Panicked => Err(TaskError::Panicked),",
        "Some(sender) => sender.send(result),",
        "fn notify_published(",
        "fn complete_panicked(&self, poll_panic: PanicPayload)",
        "fn spawn_blocking_reports_panicked_result()",
        "assert_eq!(handle.join(), Some(Err(moirai_core::TaskError::Panicked)))",
    ] {
        assert!(
            source.contains(required),
            "public handle panic containment must retain {required}"
        );
    }
}
