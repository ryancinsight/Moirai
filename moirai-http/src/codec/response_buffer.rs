use std::io;

use moirai_async::io::AsyncReadExt;

use crate::wire::{READ_BLOCK_BYTES, append_exact};

/// Bounded response ingress. Consumed framing bytes can leave the buffer while
/// still counting against the total wire budget.
pub(super) struct ResponseBuffer<'a, S> {
    stream: &'a mut S,
    bytes: Vec<u8>,
    start: usize,
    end: usize,
    received: usize,
    limit: usize,
}

impl<'a, S: AsyncReadExt + Unpin> ResponseBuffer<'a, S> {
    pub(super) fn new(stream: &'a mut S, limit: usize) -> Self {
        Self {
            stream,
            bytes: Vec::new(),
            start: 0,
            end: 0,
            received: 0,
            limit,
        }
    }

    #[expect(clippy::indexing_slicing, reason = "start <= end <= bytes.len()")]
    pub(super) fn pending(&self) -> &[u8] {
        &self.bytes[self.start..self.end]
    }

    pub(super) fn consume(&mut self, len: usize) {
        debug_assert!(len <= self.pending().len(), "consume only buffered bytes");
        self.start = self
            .start
            .checked_add(len)
            .expect("consumed buffered bytes");
    }

    fn remaining(&self) -> usize {
        self.limit.saturating_sub(self.received)
    }

    fn compact(&mut self) {
        if self.start != 0 {
            let retained = self.pending().len();
            self.bytes.copy_within(self.start..self.end, 0);
            self.end = retained;
            self.start = 0;
        }
    }

    #[expect(
        clippy::indexing_slicing,
        reason = "read window is inside the initialized buffer"
    )]
    pub(super) async fn fill(&mut self) -> io::Result<usize> {
        let budget = self.remaining();
        if budget == 0 {
            return Err(over_limit());
        }
        self.compact();
        if self.end == self.bytes.len() {
            let window = self.end.saturating_add(budget.min(READ_BLOCK_BYTES));
            let capacity = self.bytes.capacity();
            self.bytes.resize(
                if self.end < capacity {
                    window.min(capacity)
                } else {
                    window
                },
                0,
            );
        }
        let end = self.end.saturating_add(budget).min(self.bytes.len());
        let count = self.stream.read(&mut self.bytes[self.end..end]).await?;
        self.end = self.end.saturating_add(count);
        self.received = self.received.saturating_add(count);
        Ok(count)
    }

    /// Read a framing line in place, scanning only newly available bytes and
    /// the last byte from the previous read in case it starts the delimiter.
    #[expect(
        clippy::indexing_slicing,
        reason = "scan and line bounds come from pending()"
    )]
    async fn read_line(&mut self) -> io::Result<&str> {
        let mut scanned = 0;
        let len = loop {
            let pending = self.pending();
            if let Some(offset) = pending[scanned..]
                .windows(2)
                .position(|pair| pair == b"\r\n")
            {
                break scanned.saturating_add(offset);
            }
            scanned = pending.len().saturating_sub(1);
            if self.fill().await? == 0 {
                return Err(eof("CRLF line"));
            }
        };
        let start = self.start;
        self.consume(len.saturating_add(2));
        str::from_utf8(&self.bytes[start..start.saturating_add(len)])
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "non-UTF8 header line"))
    }

    fn check_available(&self, len: usize) -> io::Result<()> {
        if len > self.pending().len().saturating_add(self.remaining()) {
            return Err(over_limit());
        }
        Ok(())
    }

    /// Drain prefetched bytes, then read directly into the caller's buffer.
    /// The caller reserves the corresponding wire budget with check_available.
    async fn read_exact(&mut self, output: &mut [u8]) -> io::Result<()> {
        let prefetched = output.len().min(self.pending().len());
        let (head, tail) = output.split_at_mut(prefetched);
        head.copy_from_slice(self.pending().split_at(prefetched).0);
        self.consume(prefetched);
        self.stream.read_exact(tail).await?;
        self.received = self.received.saturating_add(tail.len());
        Ok(())
    }

    /// Grow the body as data arrives, using one bounded window at a time so an
    /// advertised length alone cannot trigger a body-sized allocation.
    pub(super) async fn append_body(&mut self, output: &mut Vec<u8>, len: usize) -> io::Result<()> {
        self.check_available(len)?;
        let prefetched = len.min(self.pending().len());
        let prefix = self.bytes.split_at(self.start).1.split_at(prefetched).0;
        append_exact(self.stream, output, prefix, len, self.limit).await?;
        self.consume(prefetched);
        self.received = self.received.saturating_add(len.saturating_sub(prefetched));
        Ok(())
    }

    pub(super) async fn read_chunked(&mut self) -> io::Result<Vec<u8>> {
        let mut body = Vec::new();
        loop {
            let line = self.read_line().await?;
            let size_field = line.split(';').next().unwrap_or("").trim();
            let size = usize::from_str_radix(size_field, 16)
                .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "bad chunk size"))?;
            if size == 0 {
                while !self.read_line().await?.is_empty() {}
                return Ok(body);
            }
            self.append_body(&mut body, size).await?;
            let mut crlf = [0; 2];
            self.check_available(crlf.len())?;
            self.read_exact(&mut crlf).await?;
            if crlf != *b"\r\n" {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "missing chunk CRLF",
                ));
            }
        }
    }

    pub(super) async fn read_to_eof(mut self) -> io::Result<Vec<u8>> {
        while self.remaining() != 0 {
            if self.start == 0 && self.end == self.bytes.capacity() {
                // Check for EOF before growing a full allocation.
                let mut byte = [0];
                if self.stream.read(&mut byte).await? == 0 {
                    break;
                }
                self.bytes.extend_from_slice(&byte);
                self.end = self.end.saturating_add(1);
                self.received = self.received.saturating_add(1);
                continue;
            }
            if self.fill().await? == 0 {
                break;
            }
        }
        // A single byte distinguishes EOF at the inclusive limit from an
        // over-limit response without growing the buffer.
        if self.remaining() == 0 && self.stream.read(&mut [0]).await? != 0 {
            return Err(over_limit());
        }
        if self.pending().len() < READ_BLOCK_BYTES / 2 {
            return Ok(self.pending().to_vec());
        }
        self.compact();
        self.bytes.truncate(self.end);
        Ok(self.bytes)
    }
}

pub(super) fn eof(what: &str) -> io::Error {
    io::Error::new(
        io::ErrorKind::UnexpectedEof,
        format!("connection closed while reading {what}"),
    )
}

fn over_limit() -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, "response exceeds maximum size")
}
