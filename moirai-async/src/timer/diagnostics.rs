//! Bounded, typed observations from the shared timer driver.

use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{Receiver, SyncSender, TryRecvError, TrySendError, sync_channel};
use std::sync::{Arc, Mutex};
use std::time::Instant;

/// An observation from the shared timer driver.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum TimerEvent {
    /// The driver reached a registration's wake point.
    Wake {
        /// Time between the deadline and the observation, in nanoseconds.
        lateness_ns: u128,
    },
    /// A registration's waker panicked during notification.
    WakerPanicked {
        /// Whether dropping the panic payload also panicked.
        payload_drop_panicked: bool,
    },
}

/// The process-wide timer event subscription.
///
/// A slow reader can miss events when its queue fills. Use
/// [`Self::dropped_events`] to detect this. Dropping the subscription permits
/// another consumer to subscribe.
pub struct TimerEvents {
    channel: &'static EventChannel,
    receiver: Receiver<TimerEvent>,
    dropped: Arc<AtomicUsize>,
}

impl TimerEvents {
    /// Read the next queued event without blocking.
    ///
    /// # Errors
    ///
    /// Returns [`TryRecvError::Empty`] while the queue is empty.
    pub fn try_recv(&self) -> Result<TimerEvent, TryRecvError> {
        self.receiver.try_recv()
    }

    /// Number of events dropped because this subscription's queue was full.
    #[must_use]
    pub fn dropped_events(&self) -> usize {
        self.dropped.load(Ordering::Relaxed)
    }
}

impl Drop for TimerEvents {
    fn drop(&mut self) {
        let mut slot = self
            .channel
            .subscriber
            .lock()
            .expect("timer subscription mutex poisoned");
        *slot = None;
        self.channel.active.store(false, Ordering::Relaxed);
    }
}

/// Subscribe to timer events with at most `capacity` events queued.
///
/// Returns [`None`] when a subscription already exists. The driver drops
/// events on a full queue so observing timers cannot apply backpressure to
/// timer completion.
///
/// # Examples
///
/// ```
/// use std::num::NonZeroUsize;
/// use moirai_async::timer::diagnostics::subscribe;
///
/// let events = subscribe(NonZeroUsize::MIN).expect("first subscription");
/// assert_eq!(events.dropped_events(), 0);
/// ```
pub fn subscribe(capacity: NonZeroUsize) -> Option<TimerEvents> {
    EVENTS.subscribe(capacity)
}

struct Subscriber {
    sender: SyncSender<TimerEvent>,
    dropped: Arc<AtomicUsize>,
}

struct EventChannel {
    active: AtomicBool,
    subscriber: Mutex<Option<Subscriber>>,
}

impl EventChannel {
    const fn new() -> Self {
        Self {
            active: AtomicBool::new(false),
            subscriber: Mutex::new(None),
        }
    }

    fn subscribe(&'static self, capacity: NonZeroUsize) -> Option<TimerEvents> {
        let (sender, receiver) = sync_channel(capacity.get());
        let dropped = Arc::new(AtomicUsize::new(0));
        let mut slot = self
            .subscriber
            .lock()
            .expect("timer subscription mutex poisoned");
        if slot.is_some() {
            return None;
        }
        *slot = Some(Subscriber {
            sender,
            dropped: Arc::clone(&dropped),
        });
        self.active.store(true, Ordering::Relaxed);
        Some(TimerEvents {
            channel: self,
            receiver,
            dropped,
        })
    }

    fn publish(&self, event: impl FnOnce() -> TimerEvent) {
        // The flag avoids taking the mutex when nobody is observing timers.
        // The slot under the mutex remains authoritative during subscription
        // changes. The driver has already released its scheduler mutex.
        if !self.active.load(Ordering::Relaxed) {
            return;
        }
        let slot = self
            .subscriber
            .lock()
            .expect("timer subscription mutex poisoned");
        if let Some(subscriber) = slot.as_ref()
            && matches!(
                subscriber.sender.try_send(event()),
                Err(TrySendError::Full(_))
            )
        {
            subscriber.dropped.fetch_add(1, Ordering::Relaxed);
        }
    }
}

static EVENTS: EventChannel = EventChannel::new();

pub(super) fn wake(deadline: Instant) {
    let mut sample = None;
    let mut lateness_ns = || {
        *sample.get_or_insert_with(|| {
            Instant::now()
                .saturating_duration_since(deadline)
                .as_nanos()
        })
    };
    #[cfg(feature = "tracing-compat")]
    tracing::trace!(
        target: "moirai_async::timer::driver",
        lateness_ns = lateness_ns(),
        "timer driver wakes registration"
    );
    EVENTS.publish(|| TimerEvent::Wake {
        lateness_ns: lateness_ns(),
    });
}

pub(super) fn waker_panicked(payload_drop_panicked: bool) {
    #[cfg(feature = "tracing-compat")]
    tracing::error!(
        target: "moirai_async::timer::driver",
        payload_drop_panicked,
        "timer waker panicked; process-wide timer driver continues"
    );
    EVENTS.publish(|| TimerEvent::WakerPanicked {
        payload_drop_panicked,
    });
}

#[cfg(test)]
mod tests {
    use super::{EventChannel, TimerEvent};
    use std::num::NonZeroUsize;
    use std::sync::mpsc::TryRecvError;

    #[test]
    fn event_fields_are_lazy_and_queue_loss_is_local_to_the_subscription() {
        static CHANNEL: EventChannel = EventChannel::new();
        CHANNEL.publish(|| panic!("unsubscribed timer events must skip field evaluation"));
        let events = CHANNEL
            .subscribe(NonZeroUsize::MIN)
            .expect("first subscription");
        assert!(CHANNEL.subscribe(NonZeroUsize::MIN).is_none());

        CHANNEL.publish(|| TimerEvent::Wake { lateness_ns: 17 });
        CHANNEL.publish(|| TimerEvent::WakerPanicked {
            payload_drop_panicked: false,
        });
        assert_eq!(events.try_recv(), Ok(TimerEvent::Wake { lateness_ns: 17 }));
        assert_eq!(events.try_recv(), Err(TryRecvError::Empty));
        assert_eq!(events.dropped_events(), 1);

        drop(events);
        CHANNEL.publish(|| panic!("dropped subscriptions must stop field evaluation"));
        let events = CHANNEL
            .subscribe(NonZeroUsize::MIN)
            .expect("replacement subscription");
        CHANNEL.publish(|| TimerEvent::WakerPanicked {
            payload_drop_panicked: true,
        });
        assert_eq!(
            events.try_recv(),
            Ok(TimerEvent::WakerPanicked {
                payload_drop_panicked: true
            })
        );
        assert_eq!(events.dropped_events(), 0);
    }
    #[cfg(feature = "tracing-compat")]
    #[test]
    fn bridge_keeps_the_timer_target_and_fields() {
        use super::{wake, waker_panicked};
        use std::io::{self, Write};
        use std::sync::{Arc, Mutex};
        use std::time::Instant;

        #[derive(Clone, Default)]
        struct Output(Arc<Mutex<Vec<u8>>>);

        impl Write for Output {
            fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
                self.0.lock().expect("test output mutex").write(bytes)
            }

            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }

        let output = Output::default();
        let writer = output.clone();
        let subscriber = tracing_subscriber::fmt()
            .without_time()
            .with_ansi(false)
            .with_max_level(tracing::Level::TRACE)
            .with_writer(move || writer.clone())
            .finish();
        tracing::subscriber::with_default(subscriber, || {
            wake(Instant::now());
            waker_panicked(true);
        });

        let bytes = output.0.lock().expect("test output mutex");
        let log = core::str::from_utf8(&bytes).expect("test trace must be UTF-8");
        assert!(
            log.lines().any(|line| {
                line.contains("moirai_async::timer::driver")
                    && line.contains("timer driver wakes registration")
                    && line.contains("lateness_ns=")
            }),
            "{log}"
        );
        assert!(
            log.lines().any(|line| {
                line.contains("moirai_async::timer::driver")
                    && line.contains("timer waker panicked; process-wide timer driver continues")
                    && line.contains("payload_drop_panicked=true")
            }),
            "{log}"
        );
    }
}
