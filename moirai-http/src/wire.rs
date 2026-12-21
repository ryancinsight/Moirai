use std::io::{self, IoSlice, Write as _};

use moirai_async::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};

pub(crate) const READ_BLOCK_BYTES: usize = 8192;
pub(crate) const CRLF: &[u8] = b"\r\n";

const FIELD_SEPARATOR: &[u8] = b": ";
const CONTENT_LENGTH: &str = "Content-Length";

pub(crate) fn field_line_len(name: &str, value_len: usize) -> Option<usize> {
    name.len()
        .checked_add(FIELD_SEPARATOR.len())?
        .checked_add(value_len)?
        .checked_add(CRLF.len())
}

pub(crate) fn append_field(head: &mut Vec<u8>, name: &str, value: &str) {
    head.extend_from_slice(name.as_bytes());
    head.extend_from_slice(FIELD_SEPARATOR);
    head.extend_from_slice(value.as_bytes());
    head.extend_from_slice(CRLF);
}

pub(crate) fn content_length_line_len(len: usize) -> usize {
    let digits = len.checked_ilog10().map_or(1, |log| log.saturating_add(1));
    let digits = usize::try_from(digits).expect("a usize decimal width fits usize");
    field_line_len(CONTENT_LENGTH, digits).expect("a Content-Length field fits usize")
}

pub(crate) fn append_content_length(head: &mut Vec<u8>, len: usize) -> io::Result<()> {
    head.extend_from_slice(CONTENT_LENGTH.as_bytes());
    head.extend_from_slice(FIELD_SEPARATOR);
    write!(head, "{len}")?;
    head.extend_from_slice(CRLF);
    Ok(())
}

pub(crate) fn is_token(value: &str) -> bool {
    !value.is_empty()
        && value
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || b"!#$%&'*+-.^_`|~".contains(&byte))
}

pub(crate) fn valid_field_value(value: &str) -> bool {
    value
        .bytes()
        .all(|byte| byte == b'\t' || byte >= 0x20 && byte != 0x7f)
}

/// Parses an RFC 9110 §8.6 `Content-Length` (`1*DIGIT`) without accepting signs.
pub(crate) fn parse_content_length(value: &str) -> Option<usize> {
    if value.is_empty() {
        return None;
    }
    let mut acc = 0usize;
    for byte in value.bytes() {
        if !byte.is_ascii_digit() {
            return None;
        }
        acc = acc
            .checked_mul(10)?
            .checked_add(usize::from(byte.checked_sub(b'0')?))?;
    }
    Some(acc)
}

/// Read into the unused part of an initialized window, growing it only when
/// full. The caller tracks the number of bytes filled and its wire budget.
pub(crate) async fn read_window<S: AsyncRead + Unpin, const BLOCK: usize>(
    stream: &mut S,
    bytes: &mut Vec<u8>,
    filled: usize,
    budget: usize,
) -> io::Result<usize> {
    if filled == bytes.len() {
        let next = filled.saturating_add(budget.min(BLOCK));
        let capacity = bytes.capacity();
        bytes.resize(
            if filled < capacity {
                next.min(capacity)
            } else {
                next
            },
            0,
        );
    }
    let tail = bytes.split_at_mut(filled).1;
    let available = tail.len().min(budget);
    let count = stream.read(tail.split_at_mut(available).0).await?;
    if count > available {
        return Err(io::Error::other("HTTP read count exceeded its window"));
    }
    Ok(count)
}

/// Extend the output by exactly `len` bytes, consuming prefetched bytes first.
/// Grow geometrically as the output fills, up to the caller's admitted capacity.
pub(crate) async fn append_exact<S: AsyncRead + Unpin>(
    stream: &mut S,
    output: &mut Vec<u8>,
    mut prefetched: &[u8],
    len: usize,
    capacity_limit: usize,
) -> io::Result<()> {
    let end = output
        .len()
        .checked_add(len)
        .filter(|&end| end <= capacity_limit)
        .ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, "HTTP body exceeds byte bound")
        })?;
    while output.len() < end {
        let start = output.len();
        let window = READ_BLOCK_BYTES.saturating_sub(start % READ_BLOCK_BYTES);
        let next = start.saturating_add(window).min(end);
        if next > output.capacity() {
            let capacity = output
                .capacity()
                .saturating_mul(2)
                .max(next)
                .min(capacity_limit);
            output
                .try_reserve_exact(capacity.saturating_sub(start))
                .map_err(|_| {
                    io::Error::new(io::ErrorKind::InvalidData, "HTTP body allocation failed")
                })?;
        }
        output.resize(next, 0);
        let dst = output.split_at_mut(start).1;
        let (buffered, remaining) = prefetched.split_at(prefetched.len().min(dst.len()));
        let (head, tail) = dst.split_at_mut(buffered.len());
        head.copy_from_slice(buffered);
        prefetched = remaining;
        stream.read_exact(tail).await?;
    }
    Ok(())
}

/// Send a serialized head and borrowed payload in order, then flush.
pub(crate) async fn write_head_and_body<S: AsyncWrite + Unpin>(
    stream: &mut S,
    head: &[u8],
    body: &[u8],
) -> io::Result<()> {
    if body.is_empty() {
        stream.write_all(head).await?;
    } else if cfg!(windows) && u32::try_from(head.len().saturating_add(body.len())).is_err() {
        // Winsock represents slice lengths and the total written count as u32.
        stream.write_all(head).await?;
        stream.write_all(body).await?;
    } else {
        stream
            .write_all_vectored(&mut [IoSlice::new(head), IoSlice::new(body)])
            .await?;
    }
    stream.flush().await
}
