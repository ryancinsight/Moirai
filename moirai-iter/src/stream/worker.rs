//! One pinned item plus its result sender. A direct projection avoids
//! keeping a second copy of the future in a wrapping async state machine.
use core::{
    future::Future,
    pin::Pin,
    task::{Context, Poll},
};
use moirai_utils::oneshot::Sender;

pin_project_lite::pin_project! {
    pub(super) struct Publish<F: Future>{
        #[pin]
        work:F,
        sender:Option<Sender<F::Output>>,
    }
}

impl<F: Future> Publish<F> {
    pub(super) fn new(work: F, sender: Sender<F::Output>) -> Self {
        Self {
            work,
            sender: Some(sender),
        }
    }
}

impl<F: Future> Future for Publish<F> {
    type Output = ();
    #[inline]
    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<()> {
        let this = self.project();
        let tx = this.sender.as_mut().expect("live producer");
        if tx.is_closed() {
            return Poll::Ready(());
        }
        match this.work.poll(cx) {
            Poll::Ready(value) => {
                // A close racing the final poll discards the output.
                drop(this.sender.take().expect("live producer").send(value));
                Poll::Ready(())
            }
            // Close during this poll either wins registration or wakes
            // the registered task. Never wait on the user future alone.
            Poll::Pending => tx.poll_closed(cx),
        }
    }
}
