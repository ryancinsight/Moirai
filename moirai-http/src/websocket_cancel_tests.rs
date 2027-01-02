use super::*;
use std::collections::VecDeque;
use std::future::Future;
use std::pin::{Pin, pin};
use std::task::{Context, Poll, Waker};

struct PartialStream {
    input: VecDeque<u8>,
    output: Vec<u8>,
    read_limit: usize,
    write_limit: usize,
}

impl PartialStream {
    fn new(input: Vec<u8>, read_limit: usize, write_limit: usize) -> Self {
        Self {
            input: input.into_iter().collect(),
            output: Vec::new(),
            read_limit,
            write_limit,
        }
    }
}

impl AsyncRead for PartialStream {
    fn poll_read(
        mut self: Pin<&mut Self>,
        _cx: &mut Context<'_>,
        output: &mut [u8],
    ) -> Poll<io::Result<usize>> {
        if self.read_limit == 0 {
            return Poll::Pending;
        }
        let count = output.len().min(self.input.len()).min(self.read_limit);
        for slot in output.iter_mut().take(count) {
            let Some(byte) = self.input.pop_front() else {
                return Poll::Ready(Ok(0));
            };
            *slot = byte;
        }
        self.read_limit = self.read_limit.saturating_sub(count);
        Poll::Ready(Ok(count))
    }
}

impl AsyncWrite for PartialStream {
    fn poll_write(
        mut self: Pin<&mut Self>,
        _cx: &mut Context<'_>,
        input: &[u8],
    ) -> Poll<io::Result<usize>> {
        if self.write_limit == 0 {
            return Poll::Pending;
        }
        let count = input.len().min(self.write_limit);
        let bytes = input
            .get(..count)
            .expect("invariant: write count fits input slice");
        self.output.extend_from_slice(bytes);
        self.write_limit = self.write_limit.saturating_sub(count);
        Poll::Ready(Ok(count))
    }

    fn poll_flush(self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Poll::Ready(Ok(()))
    }

    fn poll_shutdown(self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Poll::Ready(Ok(()))
    }
}

fn masked_binary_frame(payload: &[u8], mask: [u8; 4]) -> Vec<u8> {
    let mut frame = vec![
        FIN | BINARY,
        MASK | u8::try_from(payload.len()).expect("test payload fits 7-bit length"),
    ];
    frame.extend_from_slice(&mask);
    frame.extend(
        payload
            .iter()
            .zip(mask.iter().cycle())
            .map(|(byte, mask_byte)| byte ^ mask_byte),
    );
    frame
}

#[test]
fn cancelled_recv_message_mid_frame_marks_stream_closed() {
    let mut input = masked_binary_frame(b"one", [1, 2, 3, 4]);
    input.extend(masked_binary_frame(b"two", [5, 6, 7, 8]));
    let mut ws = WebSocketStream::new(
        PartialStream::new(input, 2, usize::MAX),
        WebSocketConfig::default(),
        Vec::new(),
    );
    let mut cx = Context::from_waker(Waker::noop());
    {
        let future = pin!(ws.recv_message());
        assert!(future.poll(&mut cx).is_pending());
    }
    ws.stream.read_limit = usize::MAX;
    let err = moirai::block_on(ws.recv_message()).expect_err("stream must be closed after cancel");
    assert_eq!(err.kind(), io::ErrorKind::BrokenPipe);
}

#[test]
fn cancelled_send_binary_mid_frame_marks_stream_closed() {
    let mut ws = WebSocketStream::new(
        PartialStream::new(Vec::new(), usize::MAX, 2),
        WebSocketConfig::default(),
        Vec::new(),
    );
    let mut cx = Context::from_waker(Waker::noop());
    {
        let future = pin!(ws.send_binary(b"hello"));
        assert!(future.poll(&mut cx).is_pending());
    }
    assert_eq!(ws.stream.output.len(), 2);
    ws.stream.write_limit = usize::MAX;
    let err =
        moirai::block_on(ws.send_binary(b"world")).expect_err("stream must be closed after cancel");
    assert_eq!(err.kind(), io::ErrorKind::BrokenPipe);
    assert_eq!(ws.stream.output.len(), 2);
}

#[test]
fn cancelled_close_mid_write_marks_stream_closed() {
    let mut ws = WebSocketStream::new(
        PartialStream::new(Vec::new(), usize::MAX, 2),
        WebSocketConfig::default(),
        Vec::new(),
    );
    let mut cx = Context::from_waker(Waker::noop());
    {
        let future = pin!(ws.close(1000, b"bye"));
        assert!(future.poll(&mut cx).is_pending());
    }
    assert_eq!(ws.stream.output.len(), 2);
    ws.stream.write_limit = usize::MAX;
    let err =
        moirai::block_on(ws.send_binary(b"after")).expect_err("stream must be closed after cancel");
    assert_eq!(err.kind(), io::ErrorKind::BrokenPipe);
    moirai::block_on(ws.close(1000, b"")).expect("closing an already closed stream succeeds");
    assert_eq!(ws.stream.output.len(), 2);
}

#[test]
fn pre_io_validation_errors_do_not_close_stream() {
    let mut ws = WebSocketStream::new(
        PartialStream::new(Vec::new(), usize::MAX, usize::MAX),
        WebSocketConfig::default(),
        Vec::new(),
    );
    let oversized = vec![0u8; ws.config.message_bytes().saturating_add(1)];
    let size_err =
        moirai::block_on(ws.send_binary(&oversized)).expect_err("oversized payload rejected");
    assert_eq!(size_err.kind(), io::ErrorKind::InvalidData);
    let utf8_err =
        moirai::block_on(ws.close(1000, &[0xff])).expect_err("invalid UTF-8 reason rejected");
    assert_eq!(utf8_err.kind(), io::ErrorKind::InvalidInput);
    moirai::block_on(ws.send_binary(b"ok")).expect("stream remains open after pre-I/O rejection");
}
