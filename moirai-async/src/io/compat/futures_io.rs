//! Trait adapters for `futures-io` streams.

use std::io::{self, IoSlice};
use std::pin::Pin;
use std::task::{Context, Poll};

use ::futures_io::AsyncWrite as FuturesWrite;
use ::futures_io::{AsyncBufRead as FuturesBufRead, AsyncRead as FuturesRead};

use crate::io::{AsyncBufRead, AsyncRead, AsyncWrite};

/// Exposes a Moirai stream through the `futures-io` traits.
///
/// Requires an unpinned inner stream. It preserves the layout of `S` and
/// passes the caller's task context directly to the wrapped stream.
#[derive(Debug)]
#[repr(transparent)]
pub struct ToFuturesIo<S>(
    /// The wrapped Moirai stream.
    pub S,
);

impl<S: AsyncRead + Unpin> FuturesRead for ToFuturesIo<S> {
    #[inline]
    fn poll_read(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &mut [u8],
    ) -> Poll<io::Result<usize>> {
        AsyncRead::poll_read(Pin::new(&mut self.get_mut().0), cx, buf)
    }
}

impl<S: AsyncBufRead + Unpin> FuturesBufRead for ToFuturesIo<S> {
    #[inline]
    fn poll_fill_buf(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<&[u8]>> {
        AsyncBufRead::poll_fill_buf(Pin::new(&mut self.get_mut().0), cx)
    }

    #[inline]
    fn consume(self: Pin<&mut Self>, amt: usize) {
        AsyncBufRead::consume(Pin::new(&mut self.get_mut().0), amt);
    }
}

impl<S: AsyncWrite + Unpin> FuturesWrite for ToFuturesIo<S> {
    #[inline]
    fn poll_write(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<io::Result<usize>> {
        AsyncWrite::poll_write(Pin::new(&mut self.get_mut().0), cx, buf)
    }

    #[inline]
    fn poll_write_vectored(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        bufs: &[IoSlice<'_>],
    ) -> Poll<io::Result<usize>> {
        AsyncWrite::poll_write_vectored(Pin::new(&mut self.get_mut().0), cx, bufs)
    }

    #[inline]
    fn poll_flush(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        AsyncWrite::poll_flush(Pin::new(&mut self.get_mut().0), cx)
    }

    #[inline]
    fn poll_close(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        AsyncWrite::poll_shutdown(Pin::new(&mut self.get_mut().0), cx)
    }
}

/// Exposes a `futures-io` stream through the Moirai I/O traits.
///
/// Requires an unpinned inner stream. Vectored writes are forwarded, while
/// the capability hint stays at its default because `futures-io` has no hint.
#[derive(Debug)]
#[repr(transparent)]
pub struct ToMoiraiIo<S>(
    /// The wrapped `futures-io` stream.
    pub S,
);

impl<S: FuturesRead + Unpin> AsyncRead for ToMoiraiIo<S> {
    #[inline]
    fn poll_read(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &mut [u8],
    ) -> Poll<io::Result<usize>> {
        FuturesRead::poll_read(Pin::new(&mut self.get_mut().0), cx, buf)
    }
}

impl<S: FuturesBufRead + Unpin> AsyncBufRead for ToMoiraiIo<S> {
    #[inline]
    fn poll_fill_buf(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<&[u8]>> {
        FuturesBufRead::poll_fill_buf(Pin::new(&mut self.get_mut().0), cx)
    }

    #[inline]
    fn consume(self: Pin<&mut Self>, amt: usize) {
        FuturesBufRead::consume(Pin::new(&mut self.get_mut().0), amt);
    }
}

impl<S: FuturesWrite + Unpin> AsyncWrite for ToMoiraiIo<S> {
    #[inline]
    fn poll_write(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<io::Result<usize>> {
        FuturesWrite::poll_write(Pin::new(&mut self.get_mut().0), cx, buf)
    }

    #[inline]
    fn poll_write_vectored(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        bufs: &[IoSlice<'_>],
    ) -> Poll<io::Result<usize>> {
        FuturesWrite::poll_write_vectored(Pin::new(&mut self.get_mut().0), cx, bufs)
    }

    #[inline]
    fn poll_flush(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        FuturesWrite::poll_flush(Pin::new(&mut self.get_mut().0), cx)
    }

    #[inline]
    fn poll_shutdown(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        FuturesWrite::poll_close(Pin::new(&mut self.get_mut().0), cx)
    }
}
