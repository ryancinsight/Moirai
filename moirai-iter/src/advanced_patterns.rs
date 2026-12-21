//! Batch and channel iterator patterns. For a lazy indexed stage graph use [crate::pipeline].
//!
//! This module implements sophisticated iterator patterns that leverage
//! the unified channel system for zero-copy operations and optimal
//! memory utilization, based on modern iterator design principles.

#![cfg_attr(test, allow(clippy::unwrap_used, reason = "test scope"))]

/// Transfer granularity used to derive chunk widths (see `moirai-utils`,
/// which owns the per-target table).
use moirai_utils::CACHE_LINE_SIZE;

use moirai_core::channel::{ChannelConfig, ChannelError, UnifiedReceiver, UnifiedSender};

use std::{iter::FusedIterator, marker::PhantomData, time::Duration};

fn backoff_step(attempts: &mut u32) {
    let n = *attempts;
    *attempts = n.saturating_add(1);
    if n < 16 {
        std::hint::spin_loop();
    } else if n < 32 {
        std::thread::yield_now();
    } else {
        std::thread::sleep(Duration::from_micros(50));
    }
}

/// Zero-copy iterator that operates directly on channel streams
pub struct StreamingIterator<T> {
    receiver: UnifiedReceiver<T>,
    buffer: std::vec::IntoIter<T>,
    batch_size: usize,
    finished: bool,
}

impl<T> StreamingIterator<T> {
    /// Create a new streaming iterator from a channel receiver
    pub fn new(receiver: UnifiedReceiver<T>, batch_size: usize) -> Self {
        Self {
            receiver,
            buffer: Vec::new().into_iter(),
            batch_size: batch_size.max(1),
            finished: false,
        }
    }

    /// Poll once without blocking, distinguishing transient emptiness from closure.
    pub fn try_next(&mut self) -> Result<T, ChannelError> {
        if self.finished {
            return Err(ChannelError::Closed);
        }
        if let Some(item) = self.buffer.next() {
            return Ok(item);
        }
        let new_items = self.receiver.recv_batch(self.batch_size);
        if !new_items.is_empty() {
            self.buffer = new_items.into_iter();
            return self.buffer.next().ok_or(ChannelError::Empty);
        }
        if self.receiver.is_closed() {
            let tail = self.receiver.recv_batch(self.batch_size);
            if !tail.is_empty() {
                self.buffer = tail.into_iter();
                return self.buffer.next().ok_or(ChannelError::Empty);
            }
            self.finished = true;
            return Err(ChannelError::Closed);
        }
        Err(ChannelError::Empty)
    }
}

impl<T> Iterator for StreamingIterator<T> {
    type Item = T;

    fn next(&mut self) -> Option<Self::Item> {
        let mut attempts = 0_u32;
        loop {
            match self.try_next() {
                Ok(item) => return Some(item),
                Err(ChannelError::Closed) => return None,
                Err(ChannelError::Empty) => backoff_step(&mut attempts),
                Err(_) => {
                    self.finished = true;
                    return None;
                }
            }
        }
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        // We can't know the exact size since it depends on the channel
        (self.buffer.len(), None)
    }
}

impl<T> FusedIterator for StreamingIterator<T> {}

/// Producer-consumer iterator pair for parallel processing
pub struct ProducerConsumerPair<T> {
    sender: UnifiedSender<T>,
    receiver: UnifiedReceiver<T>,
    config: ChannelConfig,
}

impl<T> ProducerConsumerPair<T> {
    /// Create a new producer-consumer pair with specified capacity
    pub fn new(capacity: usize) -> Result<Self, ChannelError> {
        let config = ChannelConfig {
            capacity,
            enable_batching: true,
            batch_size: capacity.min(64),
            ..Default::default()
        };

        let (sender, receiver) = moirai_core::channel::unified_channel_with_config(config.clone())?;

        Ok(Self {
            sender,
            receiver,
            config,
        })
    }

    /// Get the producer (sender) side
    pub fn producer(&self) -> &UnifiedSender<T> {
        &self.sender
    }

    /// Get the consumer (receiver) side  
    pub fn consumer(&self) -> &UnifiedReceiver<T> {
        &self.receiver
    }

    /// Create a streaming iterator from the consumer side
    pub fn into_streaming_iter(self) -> StreamingIterator<T> {
        StreamingIterator::new(self.receiver, self.config.batch_size)
    }

    /// Split into producer and streaming iterator
    pub fn split(self) -> (UnifiedSender<T>, StreamingIterator<T>) {
        let iter = StreamingIterator::new(self.receiver, self.config.batch_size);
        (self.sender, iter)
    }
}

/// Pipeline stage for composable iterator processing
pub trait PipelineStage<Input, Output>: Send + Sync {
    /// Process a batch of inputs and produce outputs
    fn process_batch(&self, inputs: Vec<Input>) -> Vec<Output>;

    /// Get preferred batch size for this stage
    fn preferred_batch_size(&self) -> usize {
        64
    }
}

/// Map stage implementation
pub struct MapStage<F, Input, Output> {
    func: F,
    batch_size: usize,
    _phantom: PhantomData<(Input, Output)>,
}

impl<F, Input, Output> MapStage<F, Input, Output>
where
    F: Fn(Input) -> Output + Send + Sync,
{
    /// Create a new map stage applying `func` to each input.
    pub fn new(func: F) -> Self {
        Self {
            func,
            batch_size: 64,
            _phantom: PhantomData,
        }
    }

    /// Set the preferred batch size for this stage.
    pub fn with_batch_size(mut self, batch_size: usize) -> Self {
        self.batch_size = batch_size;
        self
    }
}

impl<F, Input, Output> PipelineStage<Input, Output> for MapStage<F, Input, Output>
where
    F: Fn(Input) -> Output + Send + Sync,
    Input: Send + Sync,
    Output: Send + Sync,
{
    fn process_batch(&self, inputs: Vec<Input>) -> Vec<Output> {
        inputs.into_iter().map(&self.func).collect()
    }

    fn preferred_batch_size(&self) -> usize {
        self.batch_size
    }
}

/// Filter stage implementation
pub struct FilterStage<F, T> {
    predicate: F,
    batch_size: usize,
    _phantom: PhantomData<T>,
}

impl<F, T> FilterStage<F, T>
where
    F: Fn(&T) -> bool + Send + Sync,
{
    /// Create a new filter stage keeping inputs for which `predicate` is true.
    pub fn new(predicate: F) -> Self {
        Self {
            predicate,
            batch_size: 64,
            _phantom: PhantomData,
        }
    }

    /// Set the preferred batch size for this stage.
    pub fn with_batch_size(mut self, batch_size: usize) -> Self {
        self.batch_size = batch_size;
        self
    }
}

impl<F, T> PipelineStage<T, T> for FilterStage<F, T>
where
    F: Fn(&T) -> bool + Send + Sync,
    T: Send + Sync,
{
    fn process_batch(&self, inputs: Vec<T>) -> Vec<T> {
        inputs.into_iter().filter(|x| (self.predicate)(x)).collect()
    }

    fn preferred_batch_size(&self) -> usize {
        self.batch_size
    }
}

mod batch;
pub use batch::{FilteredPipeline, IteratorPipeline, MappedPipeline};

/// Cache-aware iterator for optimal memory access patterns
pub struct CacheAwareIterator<T> {
    data: Vec<T>,
    chunk_size: usize,
    current_pos: usize,
}

impl<T: Clone> CacheAwareIterator<T> {
    /// Create a new cache-aware iterator
    pub fn new(data: Vec<T>) -> Self {
        let chunk_size = crate::cache::elements_per_bytes::<T>(CACHE_LINE_SIZE);
        Self {
            data,
            chunk_size,
            current_pos: 0,
        }
    }

    /// Process in cache-friendly chunks
    pub fn process_chunks<F, R>(self, processor: F) -> Vec<R>
    where
        F: FnMut(&[T]) -> R,
    {
        self.data.chunks(self.chunk_size).map(processor).collect()
    }

    /// Apply function with cache prefetching hints
    pub fn map_with_prefetch<F, R>(self, func: F) -> Vec<R>
    where
        F: Fn(T) -> R + Send + Sync,
        T: Send,
        R: Send,
    {
        let mut results = Vec::with_capacity(self.data.len());
        let step = self.chunk_size;
        let mut iter = self.data.into_iter();
        let mut idx = 0_usize;
        while let Some(item) = iter.next() {
            if idx.is_multiple_of(step)
                && let Some(ahead) = iter.as_slice().get(step - 1)
            {
                // SAFETY: `ahead` is a shared reference to a live initialized element.
                unsafe {
                    crate::cache::prefetch_read_data(core::ptr::from_ref(ahead).cast::<u8>(), 0);
                }
            }
            results.push(func(item));
            idx += 1;
        }
        results
    }
}

impl<T: Clone> Iterator for CacheAwareIterator<T> {
    type Item = T;

    fn next(&mut self) -> Option<Self::Item> {
        if self.current_pos >= self.data.len() {
            return None;
        }

        let item = self.data[self.current_pos].clone();
        self.current_pos += 1;

        if self.current_pos.is_multiple_of(self.chunk_size)
            && let Some(ahead) = self.data.get(self.current_pos)
        {
            // SAFETY: `ahead` is a shared reference to a live initialized element.
            unsafe {
                crate::cache::prefetch_read_data(core::ptr::from_ref(ahead).cast::<u8>(), 0);
            }
        }

        Some(item)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let remaining = self.data.len() - self.current_pos;
        (remaining, Some(remaining))
    }
}

impl<T: Clone> ExactSizeIterator for CacheAwareIterator<T> {}
impl<T: Clone> FusedIterator for CacheAwareIterator<T> {}

/// Advanced iterator entry points
pub fn streaming_from_channel<T>(receiver: UnifiedReceiver<T>) -> StreamingIterator<T> {
    StreamingIterator::new(receiver, 64)
}

/// Create a bounded producer-consumer channel pair with the given capacity.
pub fn producer_consumer_channel<T>(
    capacity: usize,
) -> Result<ProducerConsumerPair<T>, ChannelError> {
    ProducerConsumerPair::new(capacity)
}

/// Create a cache-aware iterator over the given data.
pub fn cache_aware_iter<T: Clone>(data: Vec<T>) -> CacheAwareIterator<T> {
    CacheAwareIterator::new(data)
}

/// Create an iterator pipeline over the given data.
pub fn pipeline<T>(data: Vec<T>) -> IteratorPipeline<T> {
    IteratorPipeline::from_vec(data)
}

#[cfg(test)]
mod tests {
    use super::*;
    use moirai_core::channel::unified;

    #[test]
    fn test_streaming_iterator() {
        let (sender, receiver) = unified::unified_channel::<i32>(16).unwrap();

        // Send some data
        for i in 0..10 {
            sender.send(i).unwrap();
        }

        // Create streaming iterator
        let mut iter = StreamingIterator::new(receiver, 5);

        // Collect some items
        let mut collected = Vec::new();
        for _ in 0..5 {
            if let Some(item) = iter.next() {
                collected.push(item);
            }
        }

        assert_eq!(collected.len(), 5);
    }

    #[test]
    fn test_producer_consumer_pair() {
        let pair = ProducerConsumerPair::<i32>::new(32).unwrap();
        let producer = pair.producer();

        // Send some data
        for i in 0..5 {
            producer.send(i).unwrap();
        }

        // Need to close the channel so the iterator knows when to stop
        // For now, just use take() to limit the iteration
        let iter = pair.into_streaming_iter();
        let collected: Vec<_> = iter.take(5).collect();

        assert_eq!(collected, vec![0, 1, 2, 3, 4]);
    }

    #[test]
    fn test_pipeline_basic() {
        let data = vec![1, 2, 3, 4, 5];

        let result = pipeline(data).map(|x| x * 2).filter(|&x| x > 4).collect();

        assert_eq!(result, vec![6, 8, 10]);
    }

    #[test]
    fn test_cache_aware_iterator() {
        let data = (0..100).collect::<Vec<i32>>();
        let iter = CacheAwareIterator::new(data.clone());

        let collected: Vec<_> = iter.take(10).collect();
        assert_eq!(collected, (0..10).collect::<Vec<_>>());
    }

    #[test]
    fn test_pipeline_chaining() {
        let data = vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10];

        let result = pipeline(data)
            .filter(|&x| x % 2 == 0) // Keep even numbers: [2, 4, 6, 8, 10]
            .map(|x| x * x) // Square them: [4, 16, 36, 64, 100]
            .filter(|&x| x < 50) // Keep < 50: [4, 16, 36]
            .collect();

        assert_eq!(result, vec![4, 16, 36]);
    }
}
