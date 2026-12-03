use std::io::{self, IoSlice};

use moirai_async::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};

pub(crate) const READ_BLOCK_BYTES: usize = 8192;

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
