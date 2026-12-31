//! Thread-local bound on nested inline polls.

const ASYNC_INLINE_POLL_DEPTH_LIMIT: usize = 1;

melinoe::thread_cached! {
    mod async_inline_poll_depth: usize = 0;
}

pub(super) struct InlinePollDepthGuard {
    previous: usize,
}

impl InlinePollDepthGuard {
    pub(super) fn try_enter() -> Option<Self> {
        async_inline_poll_depth::with_cell(|depth| {
            let previous = depth.get();
            (previous < ASYNC_INLINE_POLL_DEPTH_LIMIT).then(|| {
                depth.set(previous + 1);
                Self { previous }
            })
        })
    }
}

impl Drop for InlinePollDepthGuard {
    fn drop(&mut self) {
        async_inline_poll_depth::set(self.previous);
    }
}
