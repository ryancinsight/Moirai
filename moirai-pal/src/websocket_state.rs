//! Browser WebSocket receive state shared by the WebAssembly PAL and tests.

use std::collections::VecDeque;
use std::future::Future;
use std::io;
use std::pin::Pin;
use std::sync::{Arc, Mutex, MutexGuard};
use std::task::{Context, Poll, Waker};

use moirai_core::bytes::{ByteSize, ByteSizeError, byte_count, try_byte_size_usize};

/// Default maximum size of one browser WebSocket message, in bytes.
pub const DEFAULT_MAX_MESSAGE_BYTES: usize = 8 * 1024 * 1024;

/// Default maximum number of messages retained per browser WebSocket.
pub const DEFAULT_MAX_QUEUED_MESSAGES: usize = 64;

/// Limits applied before browser data is copied into Rust-owned memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WebSocketLimits {
    max_message_bytes: usize,
    max_queued_messages: usize,
}

impl WebSocketLimits {
    /// Construct limits with non-zero message and queue bounds.
    ///
    /// # Errors
    ///
    /// Returns [`io::ErrorKind::InvalidInput`] when either bound is zero.
    #[deprecated(
        since = "0.16.0",
        note = "use `WebSocketLimits::with_message_size` with `moirai_core::bytes::ByteSize`"
    )]
    pub fn new(max_message_bytes: usize, max_queued_messages: usize) -> io::Result<Self> {
        Self::from_bytes(max_message_bytes, max_queued_messages)
    }

    fn from_bytes(max_message_bytes: usize, max_queued_messages: usize) -> io::Result<Self> {
        if max_message_bytes == 0 || max_queued_messages == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "WebSocket limits must be non-zero",
            ));
        }

        Ok(Self {
            max_message_bytes,
            max_queued_messages,
        })
    }

    /// Construct limits with a typed message size and a non-zero queue bound.
    ///
    /// # Errors
    ///
    /// Returns [`io::ErrorKind::InvalidInput`] when `max_message_size` is not
    /// a whole number of bytes, does not fit in `usize`, or is zero, or when
    /// `max_queued_messages` is zero.
    pub fn with_message_size(
        max_message_size: ByteSize,
        max_queued_messages: usize,
    ) -> io::Result<Self> {
        Self::from_bytes(byte_count(max_message_size)?, max_queued_messages)
    }

    /// Return the maximum size accepted in one message.
    ///
    /// # Errors
    /// Returns [`ByteSizeError::TooLarge`] when the raw limit is above
    /// [`moirai_core::bytes::MAX_BYTES`], such as a `usize::MAX` "no limit".
    pub fn max_message_size(self) -> Result<ByteSize, ByteSizeError> {
        try_byte_size_usize(self.max_message_bytes)
    }

    /// Return the maximum number of bytes accepted in one message.
    #[must_use]
    #[deprecated(
        since = "0.16.0",
        note = "use `WebSocketLimits::max_message_size` with `moirai_core::bytes::ByteSize`"
    )]
    pub const fn max_message_bytes(self) -> usize {
        self.max_message_bytes
    }

    /// The message bound in bytes, for the per-message hot path.
    pub(crate) const fn message_bytes(self) -> usize {
        self.max_message_bytes
    }

    /// Return the maximum number of messages retained for one connection.
    #[must_use]
    pub const fn max_queued_messages(self) -> usize {
        self.max_queued_messages
    }
}

impl Default for WebSocketLimits {
    fn default() -> Self {
        Self {
            max_message_bytes: DEFAULT_MAX_MESSAGE_BYTES,
            max_queued_messages: DEFAULT_MAX_QUEUED_MESSAGES,
        }
    }
}

#[derive(Debug, Clone, Copy)]
enum WebSocketStatus {
    Connecting,
    Open,
    Closed {
        code: u16,
    },
    Failed {
        kind: io::ErrorKind,
        message: &'static str,
    },
}

#[derive(Debug)]
pub(crate) struct WebSocketState {
    status: WebSocketStatus,
    incoming: VecDeque<Vec<u8>>,
    waiter: Option<WaiterRegistration>,
    #[cfg(any(target_arch = "wasm32", test))]
    open_waiter: Option<WaiterRegistration>,
    next_waiter_id: u64,
    limits: WebSocketLimits,
}

#[derive(Debug)]
struct WaiterRegistration {
    id: u64,
    waker: Waker,
}

impl WebSocketState {
    pub(crate) fn new(limits: WebSocketLimits) -> Self {
        Self {
            status: WebSocketStatus::Connecting,
            // Defer allocation until a message arrives. The caller controls
            // the queue bound, so eagerly reserving that entire bound would
            // turn a valid policy value into an unbounded allocation request.
            incoming: VecDeque::new(),
            waiter: None,
            #[cfg(any(target_arch = "wasm32", test))]
            open_waiter: None,
            next_waiter_id: 1,
            limits,
        }
    }

    pub(crate) fn open(&mut self) -> bool {
        if matches!(self.status, WebSocketStatus::Connecting) {
            self.status = WebSocketStatus::Open;
            true
        } else {
            false
        }
    }

    #[cfg(any(target_arch = "wasm32", test))]
    pub(crate) fn take_open_waiter(&mut self) -> Option<Waker> {
        self.open_waiter
            .take()
            .map(|registration| registration.waker)
    }

    #[cfg(any(target_arch = "wasm32", test))]
    fn poll_open(&mut self, cx: &Context<'_>, waiter_id: &mut Option<u64>) -> Poll<io::Result<()>> {
        match self.status {
            WebSocketStatus::Connecting => {
                if let Some(waiter) = &mut self.open_waiter {
                    if Some(waiter.id) != *waiter_id {
                        return Poll::Ready(Err(io::Error::new(
                            io::ErrorKind::AlreadyExists,
                            "only one WebSocket OPEN waiter may be pending",
                        )));
                    }
                    waiter.waker = cx.waker().clone();
                } else {
                    let id = self.new_waiter_id();
                    *waiter_id = Some(id);
                    self.open_waiter = Some(WaiterRegistration {
                        id,
                        waker: cx.waker().clone(),
                    });
                }
                Poll::Pending
            }
            WebSocketStatus::Open => {
                *waiter_id = None;
                Poll::Ready(Ok(()))
            }
            WebSocketStatus::Closed { code } => {
                *waiter_id = None;
                Poll::Ready(Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    format!("WebSocket closed with code {code} before OPEN"),
                )))
            }
            WebSocketStatus::Failed { kind, message } => {
                *waiter_id = None;
                Poll::Ready(Err(io::Error::new(kind, message)))
            }
        }
    }

    fn new_waiter_id(&mut self) -> u64 {
        let id = self.next_waiter_id;
        self.next_waiter_id = self.next_waiter_id.checked_add(1).unwrap_or(1);
        id
    }

    pub(crate) fn enqueue_message(&mut self, message: Vec<u8>) -> MessageEnqueue {
        if message.len() > self.limits.message_bytes() {
            let waker = self.fail(
                io::ErrorKind::InvalidData,
                "WebSocket message exceeds configured byte bound",
            );
            return MessageEnqueue::Rejected {
                error: io::Error::new(
                    io::ErrorKind::InvalidData,
                    "WebSocket message exceeds configured byte bound",
                ),
                waker,
            };
        }

        if self.incoming.len() >= self.limits.max_queued_messages() {
            let waker = self.fail(
                io::ErrorKind::OutOfMemory,
                "WebSocket receive queue exceeds configured message bound",
            );
            return MessageEnqueue::Rejected {
                error: io::Error::new(
                    io::ErrorKind::OutOfMemory,
                    "WebSocket receive queue exceeds configured message bound",
                ),
                waker,
            };
        }

        if matches!(self.status, WebSocketStatus::Connecting) {
            self.status = WebSocketStatus::Open;
        }
        if !matches!(self.status, WebSocketStatus::Open) {
            return MessageEnqueue::Rejected {
                error: io::Error::new(
                    io::ErrorKind::BrokenPipe,
                    "WebSocket is no longer accepting messages",
                ),
                waker: None,
            };
        }

        if self.incoming.try_reserve(1).is_err() {
            let waker = self.fail(
                io::ErrorKind::OutOfMemory,
                "WebSocket receive queue could not reserve capacity",
            );
            return MessageEnqueue::Rejected {
                error: io::Error::new(
                    io::ErrorKind::OutOfMemory,
                    "WebSocket receive queue could not reserve capacity",
                ),
                waker,
            };
        }

        self.incoming.push_back(message);
        MessageEnqueue::Accepted(self.waiter.take().map(|registration| registration.waker))
    }

    pub(crate) fn close(&mut self, code: u16) -> Option<Waker> {
        if matches!(
            self.status,
            WebSocketStatus::Connecting | WebSocketStatus::Open
        ) {
            self.status = WebSocketStatus::Closed { code };
            self.waiter.take().map(|registration| registration.waker)
        } else {
            None
        }
    }

    pub(crate) fn fail(&mut self, kind: io::ErrorKind, message: &'static str) -> Option<Waker> {
        if matches!(
            self.status,
            WebSocketStatus::Connecting | WebSocketStatus::Open
        ) {
            self.incoming.clear();
            self.status = WebSocketStatus::Failed { kind, message };
            self.waiter.take().map(|registration| registration.waker)
        } else {
            None
        }
    }

    pub(crate) fn take_message(&mut self) -> io::Result<Vec<u8>> {
        if let Some(message) = self.incoming.pop_front() {
            return Ok(message);
        }

        match self.status {
            WebSocketStatus::Connecting | WebSocketStatus::Open => Err(io::Error::new(
                io::ErrorKind::WouldBlock,
                "WebSocket has no message available",
            )),
            WebSocketStatus::Closed { code } => Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                format!("WebSocket closed with code {code}"),
            )),
            WebSocketStatus::Failed { kind, message } => Err(io::Error::new(kind, message)),
        }
    }

    fn poll_receive(
        &mut self,
        cx: &Context<'_>,
        waiter_id: &mut Option<u64>,
    ) -> Poll<io::Result<Vec<u8>>> {
        if let Some(message) = self.incoming.pop_front() {
            self.waiter = None;
            *waiter_id = None;
            return Poll::Ready(Ok(message));
        }

        match self.status {
            WebSocketStatus::Connecting | WebSocketStatus::Open => {
                if let Some(waiter) = &mut self.waiter {
                    if Some(waiter.id) != *waiter_id {
                        return Poll::Ready(Err(io::Error::new(
                            io::ErrorKind::AlreadyExists,
                            "only one WebSocket receive may be pending",
                        )));
                    }
                    waiter.waker = cx.waker().clone();
                } else {
                    let id = self.new_waiter_id();
                    *waiter_id = Some(id);
                    self.waiter = Some(WaiterRegistration {
                        id,
                        waker: cx.waker().clone(),
                    });
                }
                Poll::Pending
            }
            WebSocketStatus::Closed { code } => {
                *waiter_id = None;
                Poll::Ready(Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    format!("WebSocket closed with code {code}"),
                )))
            }
            WebSocketStatus::Failed { kind, message } => {
                *waiter_id = None;
                Poll::Ready(Err(io::Error::new(kind, message)))
            }
        }
    }

    fn clear_waiter(&mut self, candidate: Option<u64>) {
        Self::clear_waiter_registration(&mut self.waiter, candidate);
    }

    #[cfg(any(target_arch = "wasm32", test))]
    fn clear_open_waiter(&mut self, candidate: Option<u64>) {
        Self::clear_waiter_registration(&mut self.open_waiter, candidate);
    }

    fn clear_waiter_registration(waiter: &mut Option<WaiterRegistration>, candidate: Option<u64>) {
        if let Some(candidate) = candidate
            && waiter
                .as_ref()
                .is_some_and(|registration| registration.id == candidate)
        {
            *waiter = None;
        }
    }
}

pub(crate) enum MessageEnqueue {
    Accepted(Option<Waker>),
    Rejected {
        error: io::Error,
        waker: Option<Waker>,
    },
}

fn lock_state<'a>(
    state: &'a Arc<Mutex<WebSocketState>>,
) -> io::Result<MutexGuard<'a, WebSocketState>> {
    state
        .lock()
        .map_err(|_| io::Error::other("WebSocket receive state lock is poisoned"))
}

fn poll_state_future<T>(
    state: &Arc<Mutex<WebSocketState>>,
    registered_id: &mut Option<u64>,
    cx: &mut Context<'_>,
    poll: impl FnOnce(&mut WebSocketState, &Context<'_>, &mut Option<u64>) -> Poll<io::Result<T>>,
) -> Poll<io::Result<T>> {
    let mut state = match lock_state(state) {
        Ok(state) => state,
        Err(error) => return Poll::Ready(Err(error)),
    };
    poll(&mut state, cx, registered_id)
}

fn clear_registered_waiter(
    state: &Arc<Mutex<WebSocketState>>,
    registered_id: Option<u64>,
    clear: impl FnOnce(&mut WebSocketState, Option<u64>),
) {
    if let Ok(mut state) = state.lock() {
        clear(&mut state, registered_id);
    }
}

/// A cancellation-safe future for the next browser WebSocket message.
#[must_use = "poll the future to observe the next WebSocket message"]
pub struct WebSocketReceive {
    state: Arc<Mutex<WebSocketState>>,
    registered_id: Option<u64>,
}

impl WebSocketReceive {
    pub(crate) fn new(state: Arc<Mutex<WebSocketState>>) -> Self {
        Self {
            state,
            registered_id: None,
        }
    }
}

impl Future for WebSocketReceive {
    type Output = io::Result<Vec<u8>>;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let this = self.get_mut();
        poll_state_future(
            &this.state,
            &mut this.registered_id,
            cx,
            WebSocketState::poll_receive,
        )
    }
}

impl Drop for WebSocketReceive {
    fn drop(&mut self) {
        clear_registered_waiter(
            &self.state,
            self.registered_id,
            WebSocketState::clear_waiter,
        );
    }
}

/// A cancellation-safe future that resolves when a browser WebSocket is OPEN.
#[cfg(any(target_arch = "wasm32", test))]
#[must_use = "poll the future to observe WebSocket OPEN"]
pub struct WebSocketOpen {
    state: Arc<Mutex<WebSocketState>>,
    registered_id: Option<u64>,
}

impl WebSocketOpen {
    pub(crate) fn new(state: Arc<Mutex<WebSocketState>>) -> Self {
        Self {
            state,
            registered_id: None,
        }
    }
}

#[cfg(any(target_arch = "wasm32", test))]
impl Future for WebSocketOpen {
    type Output = io::Result<()>;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let this = self.get_mut();
        poll_state_future(
            &this.state,
            &mut this.registered_id,
            cx,
            WebSocketState::poll_open,
        )
    }
}

#[cfg(any(target_arch = "wasm32", test))]
impl Drop for WebSocketOpen {
    fn drop(&mut self) {
        clear_registered_waiter(
            &self.state,
            self.registered_id,
            WebSocketState::clear_open_waiter,
        );
    }
}

#[cfg(test)]
#[path = "websocket_state_tests.rs"]
mod tests;
