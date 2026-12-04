//! Waker registration: a re-poll replaces the stored context on both read
//! and write paths, in both wrapping directions.

use super::{Wakes, pipe, poll_under};
use crate::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt, MoiraiCompat, TokioCompat};
use std::pin::Pin;
use std::task::Poll;
use tokio_dep as tokio;
use tokio_dep::io::{AsyncReadExt as _, AsyncWriteExt as _};

#[test]
fn tokio_read_registers_the_polling_context_and_repoll_replaces_it() {
    let (mut writer, reader) = pipe(8);
    let mut reader = TokioCompat::new(reader);
    let (first, second) = (Wakes::new(), Wakes::new());
    let mut storage = [0_u8; 4];
    let mut buf = tokio::io::ReadBuf::new(&mut storage);

    for wakes in [&first, &second] {
        let poll = poll_under(wakes, |cx| {
            tokio::io::AsyncRead::poll_read(Pin::new(&mut reader), cx, &mut buf)
        });
        assert!(matches!(poll, Poll::Pending));
        assert!(buf.filled().is_empty());
    }

    futures::executor::block_on(writer.write_all(b"xy")).expect("pipe write must succeed");
    assert_eq!((first.count(), second.count()), (0, 1));

    let poll = poll_under(&first, |cx| {
        tokio::io::AsyncRead::poll_read(Pin::new(&mut reader), cx, &mut buf)
    });
    assert!(matches!(poll, Poll::Ready(Ok(()))));
    assert_eq!(buf.filled(), b"xy");
}

#[test]
fn moirai_read_registers_the_polling_context_and_repoll_replaces_it() {
    let (mut far, near) = tokio::io::duplex(8);
    let mut near = MoiraiCompat::new(near);
    let (first, second) = (Wakes::new(), Wakes::new());
    let mut buf = [0_u8; 4];

    for wakes in [&first, &second] {
        let poll = poll_under(wakes, |cx| {
            AsyncRead::poll_read(Pin::new(&mut near), cx, &mut buf)
        });
        assert!(matches!(poll, Poll::Pending));
    }

    futures::executor::block_on(far.write_all(b"xy")).expect("duplex write must succeed");
    assert_eq!((first.count(), second.count()), (0, 1));

    let poll = poll_under(&first, |cx| {
        AsyncRead::poll_read(Pin::new(&mut near), cx, &mut buf)
    });
    assert!(matches!(poll, Poll::Ready(Ok(2))));
    assert_eq!(&buf[..2], b"xy");
}

#[test]
fn tokio_write_backpressure_wakes_the_latest_polling_context() {
    let (writer, mut reader) = pipe(3);
    let mut writer = TokioCompat::new(writer);
    let (first, second) = (Wakes::new(), Wakes::new());

    let poll = poll_under(&first, |cx| {
        tokio::io::AsyncWrite::poll_write(Pin::new(&mut writer), cx, b"abcde")
    });
    assert!(matches!(poll, Poll::Ready(Ok(3))));

    for wakes in [&first, &second] {
        let poll = poll_under(wakes, |cx| {
            tokio::io::AsyncWrite::poll_write(Pin::new(&mut writer), cx, b"de")
        });
        assert!(matches!(poll, Poll::Pending));
    }

    let mut drained = [0_u8; 2];
    futures::executor::block_on(reader.read_exact(&mut drained)).expect("pipe read must succeed");
    assert_eq!(&drained, b"ab");
    assert_eq!((first.count(), second.count()), (0, 1));

    let poll = poll_under(&first, |cx| {
        tokio::io::AsyncWrite::poll_write(Pin::new(&mut writer), cx, b"de")
    });
    assert!(matches!(poll, Poll::Ready(Ok(2))));
}

#[test]
fn moirai_write_backpressure_wakes_the_latest_polling_context() {
    let (near, mut far) = tokio::io::duplex(3);
    let mut near = MoiraiCompat::new(near);
    let (first, second) = (Wakes::new(), Wakes::new());

    let poll = poll_under(&first, |cx| {
        AsyncWrite::poll_write(Pin::new(&mut near), cx, b"abcde")
    });
    assert!(matches!(poll, Poll::Ready(Ok(3))));

    for wakes in [&first, &second] {
        let poll = poll_under(wakes, |cx| {
            AsyncWrite::poll_write(Pin::new(&mut near), cx, b"de")
        });
        assert!(matches!(poll, Poll::Pending));
    }

    let mut drained = [0_u8; 2];
    futures::executor::block_on(far.read_exact(&mut drained)).expect("duplex read must succeed");
    assert_eq!(&drained, b"ab");
    assert_eq!((first.count(), second.count()), (0, 1));

    let poll = poll_under(&first, |cx| {
        AsyncWrite::poll_write(Pin::new(&mut near), cx, b"de")
    });
    assert!(matches!(poll, Poll::Ready(Ok(2))));
}
