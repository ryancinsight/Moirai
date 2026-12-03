use std::io::{self, IoSlice};

use moirai_async::io::{AsyncWrite, AsyncWriteExt};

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
