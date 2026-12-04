//! Waker support for futures driven by scheduler workers.

use std::{
    future::Future,
    pin::{Pin, pin},
    sync::Arc,
    task::{Context, Poll, Wake, Waker},
    thread::{self, Thread},
};

thread_local! {
    static THREAD_WAKER: Waker = thread_waker();
}

struct ThreadWaker {
    thread: Thread,
}

impl Wake for ThreadWaker {
    fn wake(self: Arc<Self>) {
        self.thread.unpark();
    }

    fn wake_by_ref(self: &Arc<Self>) {
        self.thread.unpark();
    }
}

/// Run a future to completion on the current thread.
///
/// The waker unparks the current thread, so pending futures suspend the worker
/// without a polling sleep loop. Repeated calls on one thread share its waker.
pub fn block_on_current_thread<F>(future: F) -> F::Output
where
    F: Future,
{
    let mut future = pin!(future);
    THREAD_WAKER
        .try_with(|waker| drive(future.as_mut(), waker))
        // A caller can invoke block_on from a thread-local destructor after
        // this cache has been destroyed.
        .unwrap_or_else(|_| drive(future.as_mut(), &thread_waker()))
}

fn thread_waker() -> Waker {
    Waker::from(Arc::new(ThreadWaker {
        thread: thread::current(),
    }))
}

fn drive<F: Future>(mut future: Pin<&mut F>, waker: &Waker) -> F::Output {
    let mut context = Context::from_waker(waker);
    loop {
        match future.as_mut().poll(&mut context) {
            Poll::Ready(output) => return output,
            Poll::Pending => thread::park(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::block_on_current_thread;

    #[test]
    fn block_on_resolves_ready_future() {
        let value = block_on_current_thread(async { 42 });
        assert_eq!(value, 42);
    }
    #[test]
    fn repeated_and_nested_waits_share_the_thread_waker() {
        use std::{future::poll_fn, task::Poll};

        let first = block_on_current_thread(poll_fn(|cx| Poll::Ready(cx.waker().clone())));
        let nested = block_on_current_thread(async {
            block_on_current_thread(poll_fn(|cx| Poll::Ready(cx.waker().clone())))
        });
        assert!(first.will_wake(&nested));
    }

    #[test]
    fn a_pending_future_can_be_woken_from_another_thread() {
        use std::{
            future::poll_fn,
            sync::{
                atomic::{AtomicBool, Ordering},
                mpsc::channel,
            },
            task::{Poll, Waker},
        };

        let ready = AtomicBool::new(false);
        std::thread::scope(|scope| {
            let ready = &ready;
            let (send, recv) = channel::<Waker>();
            scope.spawn(move || {
                let waker = recv.recv().expect("first poll sends a waker");
                ready.store(true, Ordering::Release);
                waker.wake();
            });
            let mut send = Some(send);
            let result = block_on_current_thread(poll_fn(|cx| {
                if let Some(send) = send.take() {
                    send.send(cx.waker().clone())
                        .expect("wake thread is waiting");
                    Poll::Pending
                } else if ready.load(Ordering::Acquire) {
                    Poll::Ready(42)
                } else {
                    Poll::Pending
                }
            }));
            assert_eq!(result, 42);
        });
    }
}
