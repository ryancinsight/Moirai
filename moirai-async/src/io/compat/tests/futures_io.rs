use super::super::{ToFuturesIo, ToMoiraiIo};
use super::{Wakes, collect_moirai, payload, pipe, poll_under, send_moirai};
use crate::io::{AsyncBufRead, AsyncRead, AsyncWrite, AsyncWriteExt};
use futures::io::Cursor;
use std::io::{self, IoSlice};
use std::pin::Pin;
use std::task::{Context, Poll};

#[test]
fn stacked_bridges_transfer_through_backpressure_and_shutdown() {
    let (writer, reader) = pipe(7);
    let state = writer.clone();
    let payload = payload();
    let (_, native) = futures::executor::block_on(async {
        futures::join!(
            send_moirai(ToMoiraiIo(ToFuturesIo(writer)), &payload),
            collect_moirai(ToMoiraiIo(ToFuturesIo(reader)))
        )
    });
    assert_eq!(native, payload);
    assert!(state.lock().write_pendings > 0);
}

#[test]
fn latest_waker_is_forwarded_through_both_adapters() {
    let (mut writer, reader) = pipe(8);
    let mut reader = ToMoiraiIo(ToFuturesIo(reader));
    let (first, second) = (Wakes::new(), Wakes::new());
    let mut buffer = [0; 2];

    for wakes in [&first, &second] {
        assert!(
            poll_under(wakes, |cx| {
                AsyncRead::poll_read(Pin::new(&mut reader), cx, &mut buffer)
            })
            .is_pending()
        );
    }
    futures::executor::block_on(writer.write_all(b"xy")).expect("pipe write");
    assert_eq!((first.count(), second.count()), (0, 1));
    assert!(matches!(
        poll_under(&first, |cx| AsyncRead::poll_read(
            Pin::new(&mut reader),
            cx,
            &mut buffer
        )),
        Poll::Ready(Ok(2))
    ));
    assert_eq!(&buffer, b"xy");
}

#[test]
fn buffered_read_and_consume_preserve_the_inner_cursor() {
    use ::futures_io::AsyncBufRead as _;

    let mut reader = ToFuturesIo(ToMoiraiIo(Cursor::new(b"abcdef")));
    let cx = &mut Context::from_waker(std::task::Waker::noop());
    assert!(matches!(
        Pin::new(&mut reader).poll_fill_buf(cx),
        Poll::Ready(Ok(b"abcdef"))
    ));
    Pin::new(&mut reader).consume(2);
    assert!(matches!(
        AsyncBufRead::poll_fill_buf(Pin::new(&mut reader.0), cx),
        Poll::Ready(Ok(b"cdef"))
    ));
}

#[test]
fn vectored_write_reaches_the_inner_writer_with_both_slices() {
    struct Gather;

    impl AsyncWrite for Gather {
        fn poll_write(
            self: Pin<&mut Self>,
            _: &mut Context<'_>,
            _: &[u8],
        ) -> Poll<io::Result<usize>> {
            panic!("expected a vectored write");
        }

        fn poll_write_vectored(
            self: Pin<&mut Self>,
            _: &mut Context<'_>,
            bufs: &[IoSlice<'_>],
        ) -> Poll<io::Result<usize>> {
            assert_eq!(bufs.len(), 2);
            Poll::Ready(Ok(bufs.iter().map(|slice| slice.len()).sum()))
        }

        fn poll_flush(self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<io::Result<()>> {
            Poll::Ready(Ok(()))
        }

        fn poll_shutdown(self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<io::Result<()>> {
            Poll::Ready(Ok(()))
        }
    }

    let mut writer = ToMoiraiIo(ToFuturesIo(Gather));
    let mut slices = [IoSlice::new(b"ab"), IoSlice::new(b"cdef")];
    futures::executor::block_on(writer.write_all_vectored(&mut slices)).expect("gather write");
}
