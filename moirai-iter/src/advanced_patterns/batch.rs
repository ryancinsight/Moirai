//! Existing Vec builders materialize intermediate batches by contract.
//! The parallel terminals share the scoped pipeline with streaming clients.
use super::{FilterStage, MapStage, PipelineStage};
use moirai_core::memory::MemoryPool;
use std::{convert::Infallible, num::NonZeroUsize, sync::Arc};

const DEFAULT_RING_BUFFER_CAPACITY: usize = 1024;

fn parallel_collect<I: Send, O: Send>(
    input: Vec<I>,
    capacity: usize,
    apply: impl Fn(I) -> Option<O> + Sync,
) -> Vec<O> {
    use crate::pipeline::{SyncTask, source};
    let mut output = Vec::new();
    let workers =
        NonZeroUsize::new(moirai_executor::global().total_workers()).expect("live scheduler");
    // A zero-buffer request allows only the active handoff.
    let capacity = NonZeroUsize::new(capacity).unwrap_or(NonZeroUsize::MIN);
    source(input)
        .workers(workers)
        .stage(SyncTask, capacity, |item| Ok::<_, Infallible>(apply(item)))
        .try_for_each(|(_, item)| {
            output.extend(item);
            Ok(())
        })
        .expect("parallel collection scheduler");
    output
}

/// Advanced pipeline builder for complex iterator compositions
pub struct IteratorPipeline<T> {
    source: Vec<T>,
    channel_capacity: usize,
    memory_pool: Option<Arc<MemoryPool<T>>>,
}

impl<T> IteratorPipeline<T> {
    /// Create a new pipeline with a data source
    pub fn from_vec(data: Vec<T>) -> Self {
        Self {
            source: data,
            channel_capacity: DEFAULT_RING_BUFFER_CAPACITY,
            memory_pool: None,
        }
    }

    /// Set channel capacity for pipeline stages
    pub fn with_channel_capacity(mut self, capacity: usize) -> Self {
        self.channel_capacity = capacity;
        self
    }

    /// Recycle inputs rejected by filters before a consuming map.
    /// A map takes ownership of the input and ends the typed pool's scope.
    pub fn with_memory_pool(mut self, pool: Arc<MemoryPool<T>>) -> Self {
        self.memory_pool = Some(pool);
        self
    }

    /// Add a map stage to the pipeline
    pub fn map<F, R>(self, func: F) -> MappedPipeline<T, R, F>
    where
        F: Fn(T) -> R + Send + Sync + 'static,
        T: Send + Sync + 'static,
        R: Send + Sync + 'static,
    {
        MappedPipeline {
            source: self.source,
            stage: MapStage::new(func),
            channel_capacity: self.channel_capacity,
        }
    }

    /// Add a filter stage to the pipeline
    pub fn filter<F>(self, predicate: F) -> FilteredPipeline<T, F>
    where
        F: Fn(&T) -> bool + Send + Sync + 'static,
        T: Send + Sync + 'static,
    {
        FilteredPipeline {
            source: self.source,
            stage: FilterStage::new(predicate),
            channel_capacity: self.channel_capacity,
            memory_pool: self.memory_pool,
        }
    }

    /// Execute pipeline and collect results
    pub fn collect(self) -> Vec<T> {
        self.source
    }
}

/// Mapped pipeline stage
pub struct MappedPipeline<Input, Output, F> {
    source: Vec<Input>,
    stage: MapStage<F, Input, Output>,
    channel_capacity: usize,
}

impl<Input, Output, F> MappedPipeline<Input, Output, F>
where
    F: Fn(Input) -> Output + Send + Sync + 'static,
    Input: Send + Sync + 'static,
    Output: Send + Sync + 'static,
{
    /// Add another map stage
    pub fn map<G, R>(self, func: G) -> MappedPipeline<Output, R, G>
    where
        G: Fn(Output) -> R + Send + Sync + 'static,
        R: Send + 'static,
    {
        // Execute current stage first
        let intermediate_results = self.stage.process_batch(self.source);

        MappedPipeline {
            source: intermediate_results,
            stage: MapStage::new(func),
            channel_capacity: self.channel_capacity,
        }
    }

    /// Add a filter stage
    pub fn filter<G>(self, predicate: G) -> FilteredPipeline<Output, G>
    where
        G: Fn(&Output) -> bool + Send + Sync + 'static,
    {
        // Execute current stage first
        let intermediate_results = self.stage.process_batch(self.source);

        FilteredPipeline {
            source: intermediate_results,
            stage: FilterStage::new(predicate),
            channel_capacity: self.channel_capacity,
            memory_pool: None, // Reset pool for different operations
        }
    }

    /// Execute pipeline and collect results
    pub fn collect(self) -> Vec<Output> {
        self.stage.process_batch(self.source)
    }

    /// Run the final batch on the shared indexed pipeline, preserving order.
    /// Polling this future joins the synchronous jobs before returning.
    ///
    /// # Panics
    /// Propagates a callback panic or a failed scheduler admission.
    pub async fn collect_parallel(self) -> Vec<Output> {
        let map = self.stage.func;
        parallel_collect(self.source, self.channel_capacity, move |item| {
            Some(map(item))
        })
    }
}

/// Filtered pipeline stage
pub struct FilteredPipeline<T, F> {
    source: Vec<T>,
    stage: FilterStage<F, T>,
    channel_capacity: usize,
    memory_pool: Option<Arc<MemoryPool<T>>>,
}

fn select<T>(item: T, keep: &impl Fn(&T) -> bool, pool: Option<&MemoryPool<T>>) -> Option<T> {
    if keep(&item) {
        return Some(item);
    }
    if let Some(pool) = pool {
        pool.deallocate(item);
    }
    None
}

fn filtered<T>(input: Vec<T>, keep: &impl Fn(&T) -> bool, pool: Option<&MemoryPool<T>>) -> Vec<T> {
    input
        .into_iter()
        .filter_map(|item| select(item, keep, pool))
        .collect()
}

impl<T, F> FilteredPipeline<T, F>
where
    F: Fn(&T) -> bool + Send + Sync + 'static,
    T: Send + Sync + 'static,
{
    /// Add a map stage
    pub fn map<G, R>(self, func: G) -> MappedPipeline<T, R, G>
    where
        G: Fn(T) -> R + Send + Sync + 'static,
        R: Send + 'static,
    {
        let intermediate_results = filtered(
            self.source,
            &self.stage.predicate,
            self.memory_pool.as_deref(),
        );

        MappedPipeline {
            source: intermediate_results,
            stage: MapStage::new(func),
            channel_capacity: self.channel_capacity,
        }
    }

    /// Add another filter stage
    pub fn filter<G>(self, predicate: G) -> FilteredPipeline<T, G>
    where
        G: Fn(&T) -> bool + Send + Sync + 'static,
    {
        let intermediate_results = filtered(
            self.source,
            &self.stage.predicate,
            self.memory_pool.as_deref(),
        );

        FilteredPipeline {
            source: intermediate_results,
            stage: FilterStage::new(predicate),
            channel_capacity: self.channel_capacity,
            memory_pool: self.memory_pool,
        }
    }

    /// Execute pipeline and collect results
    pub fn collect(self) -> Vec<T> {
        filtered(
            self.source,
            &self.stage.predicate,
            self.memory_pool.as_deref(),
        )
    }

    /// Run the final batch on the shared indexed pipeline, preserving order.
    /// Polling this future joins the synchronous jobs before returning.
    ///
    /// # Panics
    /// Propagates a callback panic or a failed scheduler admission.
    pub async fn collect_parallel(self) -> Vec<T> {
        let keep = self.stage.predicate;
        let pool = self.memory_pool;
        parallel_collect(self.source, self.channel_capacity, move |item| {
            select(item, &keep, pool.as_deref())
        })
    }
}
