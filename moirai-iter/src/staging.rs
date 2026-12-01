//! Contiguous staging buffers for iterator batching.
//!
//! Both the channel splitter (`channel_fusion`) and the execution chunker
//! (`execution::hybrid::owned_chunks`) stage items in batches. These types
//! keep that staging in one value buffer plus an offset/count table instead
//! of a jagged `Vec<Vec<T>>`, so batching pays a constant number of
//! allocations no matter how many batches are live. Everything stays generic
//! over `T`, so each user monomorphizes to direct calls with no vtable.

use std::mem::MaybeUninit;

/// Contiguous row-major staging for splitter channels.
///
/// One backing store holds every channel's pending batch (`num_channels` rows
/// of `batch` slots) and `lens` records each row's fill, so staging is two
/// allocations instead of one per channel plus the outer vector.
pub(crate) struct ChannelBuffers<T> {
    /// Row-major slots; row `channel` owns `storage[channel * batch ..]`.
    /// Only the first `lens[channel]` slots of a row hold initialized values.
    storage: Vec<MaybeUninit<T>>,
    /// Per-row fill counts over the contiguous `lens` table.
    lens: Vec<usize>,
    /// Slots reserved per row.
    batch: usize,
}

impl<T> ChannelBuffers<T> {
    /// Reserve one row of `batch` slots per channel.
    pub(crate) fn new(num_channels: usize, batch: usize) -> Self {
        let mut storage = Vec::with_capacity(num_channels * batch);
        storage.resize_with(num_channels * batch, MaybeUninit::uninit);
        Self {
            storage,
            lens: vec![0; num_channels],
            batch,
        }
    }

    /// Stage one item on a channel's row.
    pub(crate) fn push(&mut self, channel: usize, item: T) {
        let slot = channel * self.batch + self.lens[channel];
        self.storage[slot].write(item);
        self.lens[channel] += 1;
    }

    /// Stage one item on every row, cloning for all but the last row.
    pub(crate) fn push_broadcast(&mut self, item: T)
    where
        T: Clone,
    {
        if self.lens.is_empty() {
            return;
        }
        let last = self.lens.len() - 1;
        for channel in 0..last {
            self.push(channel, item.clone());
        }
        self.push(last, item);
    }

    /// Staged count on a channel's row.
    pub(crate) fn len(&self, channel: usize) -> usize {
        self.lens[channel]
    }

    /// Whether a channel's row holds no staged items.
    pub(crate) fn is_empty(&self, channel: usize) -> bool {
        self.lens[channel] == 0
    }

    /// Least-loaded channel by staged count over the contiguous table.
    pub(crate) fn least_loaded(&self) -> usize {
        debug_assert!(
            !self.lens.is_empty(),
            "splitter always stages at least one channel"
        );
        let mut min_idx = 0;
        for idx in 1..self.lens.len() {
            if self.lens[idx] < self.lens[min_idx] {
                min_idx = idx;
            }
        }
        min_idx
    }

    /// Take a channel's staged items as an owned batch, resetting its length.
    pub(crate) fn take_batch(&mut self, channel: usize) -> Vec<T> {
        let base = channel * self.batch;
        let len = std::mem::replace(&mut self.lens[channel], 0);
        let mut out = Vec::with_capacity(len);
        for idx in 0..len {
            // SAFETY: slots `[base, base + len)` were written by `push` after
            // the row's last reset and are taken exactly once here.
            out.push(unsafe { self.storage[base + idx].as_ptr().read() });
        }
        out
    }
}

impl<T> Drop for ChannelBuffers<T> {
    fn drop(&mut self) {
        // A failed `send_batch` returns early with staged items still owned
        // here; drop them exactly as the former `Vec<Vec<T>>` local did.
        for channel in 0..self.lens.len() {
            for idx in 0..self.lens[channel] {
                // SAFETY: same initialized-slot invariant as `take_batch`.
                unsafe {
                    self.storage[channel * self.batch + idx]
                        .as_mut_ptr()
                        .drop_in_place()
                };
            }
        }
    }
}

/// One buffer holding every chunk back to back plus its boundary offsets.
///
/// Built in a single pass that reuses the input allocation, then split into
/// per-chunk `Vec`s with `Vec::split_off` so no element moves twice. This is
/// the one chunking implementation behind `execution::hybrid::owned_chunks`.
pub(crate) struct FlatChunks<T> {
    /// All chunk payloads concatenated; chunk `i` spans
    /// `storage[offsets[i] .. offsets[i + 1]]`.
    storage: Vec<T>,
    /// Boundary offsets with `offsets[0] == 0` and length chunks plus one.
    offsets: Vec<usize>,
}

impl<T> FlatChunks<T> {
    /// Partition `items` into chunks of at most `chunk_size`, staged in one
    /// buffer with one offset per boundary. Reuses the input allocation, so
    /// staging moves no elements.
    pub(crate) fn partition(items: Vec<T>, chunk_size: usize) -> Self {
        let chunk_size = chunk_size.max(1);
        let total = items.len();
        let mut offsets = Vec::with_capacity(total.div_ceil(chunk_size) + 1);
        offsets.push(0);
        let mut remaining = total;
        while remaining > 0 {
            let take = remaining.min(chunk_size);
            offsets.push(total - remaining + take);
            remaining -= take;
        }
        Self {
            storage: items,
            offsets,
        }
    }

    /// Number of chunks staged.
    pub(crate) fn len(&self) -> usize {
        self.offsets.len().saturating_sub(1)
    }

    /// Whether no chunk is staged.
    pub(crate) fn is_empty(&self) -> bool {
        self.offsets.len() <= 1
    }

    /// Split the staged buffer into one owned `Vec` per chunk, from back to
    /// front so each `split_off` transfers ownership without moving elements.
    pub(crate) fn into_vec_of_vec(mut self) -> Vec<Vec<T>> {
        if self.is_empty() {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(self.len());
        for idx in (1..self.offsets.len()).rev() {
            out.push(self.storage.split_off(self.offsets[idx - 1]));
        }
        out.reverse();
        out
    }
}
