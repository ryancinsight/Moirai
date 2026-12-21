//! Hybrid execution context.

use super::error::ExecutionError;
use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use super::async_ctx::AsyncContext;
use super::base::ExecutionBase;
use super::parallel::ParallelContext;

/// Hybrid context that adapts between parallel and async execution
///
/// Its [`ExecutionStrategy::Async`] arm runs CPU-bound work on the calling
/// thread, which is the right lane for inputs too small to pay for a parallel
/// fan-out; use [`AsyncContext`] directly for I/O-bound closures.
#[derive(Clone)]
pub struct HybridContext {
    pub(super) parallel_context: ParallelContext,
    pub(super) async_context: AsyncContext,
    pub(super) performance_history: Arc<Mutex<PerformanceHistory>>,
    pub(super) config: HybridConfig,
}

impl Default for HybridContext {
    fn default() -> Self {
        Self::new()
    }
}

const DEFAULT_HISTORY_CAP: usize = 1024;
const DEFAULT_ADAPTATION_FACTOR: f64 = 0.1;
const MIN_ADAPTATION_FACTOR: f64 = 0.01;
const HYSTERESIS_MARGIN: f64 = 0.05;
const EXPLORE_INTERVAL: usize = 16;

fn usize_to_f64(value: usize) -> f64 {
    let Ok(bits) = u64::try_from(value) else {
        return f64::MAX;
    };
    let hi = u32::try_from(bits >> 32).unwrap_or(u32::MAX);
    let lo = u32::try_from(bits & u64::from(u32::MAX)).unwrap_or(u32::MAX);
    f64::from(hi) * 4_294_967_296.0 + f64::from(lo)
}

fn duration_ns_per_item(duration: Duration, item_count: usize) -> f64 {
    duration.as_secs_f64() * 1e9 / usize_to_f64(item_count.max(1))
}

fn push_sample(
    samples: &mut VecDeque<f64>,
    duration: Duration,
    item_count: usize,
    history_window: usize,
) {
    let cap = history_window.max(1);
    while samples.len() >= cap {
        samples.pop_front();
    }
    samples.push_back(duration_ns_per_item(duration, item_count));
}

fn ewma(samples: &VecDeque<f64>, alpha: f64) -> f64 {
    let mut iter = samples.iter().copied();
    let Some(first) = iter.next() else {
        return f64::INFINITY;
    };
    iter.fold(first, |acc, sample| alpha * sample + (1.0 - alpha) * acc)
}

/// Configuration for hybrid execution strategy
#[derive(Debug, Clone)]
pub struct HybridConfig {
    /// Item count below which `ExecutionStrategy::Async` is selected directly.
    pub parallel_threshold: usize,
    /// Item count above which `ExecutionStrategy::Parallel` is selected directly.
    pub async_threshold: usize,
    /// EWMA smoothing factor (clamped to `[0.01, 1.0]`, defaulting to `0.1` if
    /// non-finite) applied to per-item duration observations.
    pub adaptation_factor: f64,
    /// Maximum recent per-item observations retained per strategy (at least `1`).
    pub history_window: usize,
}

impl Default for HybridConfig {
    fn default() -> Self {
        Self {
            parallel_threshold: 1000,
            async_threshold: 10000,
            adaptation_factor: DEFAULT_ADAPTATION_FACTOR,
            history_window: 10,
        }
    }
}

/// Performance history for adaptive execution decisions
#[derive(Debug)]
pub struct PerformanceHistory {
    pub(super) parallel_samples: VecDeque<f64>,
    pub(super) async_samples: VecDeque<f64>,
    pub(super) last_decision: Option<ExecutionStrategy>,
    pub(super) decision_count: usize,
}

/// Execution strategy selected by the hybrid context.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ExecutionStrategy {
    /// Run work on the parallel (CPU thread) context.
    Parallel,
    /// Run work on the calling thread, the hybrid context's choice for
    /// inputs too small for a parallel fan-out to pay off.
    Async,
}

impl Default for PerformanceHistory {
    fn default() -> Self {
        Self::new()
    }
}

impl PerformanceHistory {
    /// Create a new PerformanceHistory instance
    pub fn new() -> Self {
        Self {
            parallel_samples: VecDeque::new(),
            async_samples: VecDeque::new(),
            last_decision: None,
            decision_count: 0,
        }
    }

    /// Record a single-item parallel duration, bounded by a default cap.
    pub fn record_parallel_time(&mut self, duration: Duration) {
        self.record_parallel_sample(duration, 1, DEFAULT_HISTORY_CAP);
    }

    /// Record a single-item async duration, bounded by a default cap.
    pub fn record_async_time(&mut self, duration: Duration) {
        self.record_async_sample(duration, 1, DEFAULT_HISTORY_CAP);
    }

    /// Record a normalized parallel batch observation (ns/item), trimmed to `history_window`.
    pub fn record_parallel_sample(
        &mut self,
        duration: Duration,
        item_count: usize,
        history_window: usize,
    ) {
        push_sample(
            &mut self.parallel_samples,
            duration,
            item_count,
            history_window,
        );
        self.last_decision = Some(ExecutionStrategy::Parallel);
        self.decision_count = self.decision_count.saturating_add(1);
    }

    /// Record a normalized async batch observation (ns/item), trimmed to `history_window`.
    pub fn record_async_sample(
        &mut self,
        duration: Duration,
        item_count: usize,
        history_window: usize,
    ) {
        push_sample(
            &mut self.async_samples,
            duration,
            item_count,
            history_window,
        );
        self.last_decision = Some(ExecutionStrategy::Async);
        self.decision_count = self.decision_count.saturating_add(1);
    }

    /// Recommend strategy based on thresholds, EWMA per-item cost, bounded
    /// hysteresis, and periodic exploration of the alternate strategy.
    pub fn recommend_strategy(
        &self,
        item_count: usize,
        config: &HybridConfig,
    ) -> ExecutionStrategy {
        if item_count < config.parallel_threshold {
            return ExecutionStrategy::Async;
        }

        if item_count > config.async_threshold {
            return ExecutionStrategy::Parallel;
        }

        if self.parallel_samples.is_empty() && self.async_samples.is_empty() {
            let mid = config.parallel_threshold
                + (config.async_threshold - config.parallel_threshold) / 2;
            return if item_count < mid {
                ExecutionStrategy::Async
            } else {
                ExecutionStrategy::Parallel
            };
        }

        // Sample an unmeasured strategy instead of locking in with a fake default.
        if self.parallel_samples.is_empty() {
            return ExecutionStrategy::Parallel;
        }
        if self.async_samples.is_empty() {
            return ExecutionStrategy::Async;
        }

        let alpha = if config.adaptation_factor.is_finite() {
            config.adaptation_factor.clamp(MIN_ADAPTATION_FACTOR, 1.0)
        } else {
            DEFAULT_ADAPTATION_FACTOR
        };
        let parallel_cost = ewma(&self.parallel_samples, alpha);
        let async_cost = ewma(&self.async_samples, alpha);

        let preferred = match self.last_decision {
            Some(ExecutionStrategy::Parallel) => {
                if async_cost < parallel_cost * (1.0 - HYSTERESIS_MARGIN) {
                    ExecutionStrategy::Async
                } else {
                    ExecutionStrategy::Parallel
                }
            }
            Some(ExecutionStrategy::Async) => {
                if parallel_cost < async_cost * (1.0 - HYSTERESIS_MARGIN) {
                    ExecutionStrategy::Parallel
                } else {
                    ExecutionStrategy::Async
                }
            }
            None => {
                if parallel_cost < async_cost {
                    ExecutionStrategy::Parallel
                } else {
                    ExecutionStrategy::Async
                }
            }
        };

        if self.decision_count > 0 && self.decision_count.is_multiple_of(EXPLORE_INTERVAL) {
            match preferred {
                ExecutionStrategy::Parallel => ExecutionStrategy::Async,
                ExecutionStrategy::Async => ExecutionStrategy::Parallel,
            }
        } else {
            preferred
        }
    }
}

impl HybridContext {
    /// Create a new hybrid context with default configuration
    pub fn new() -> Self {
        Self {
            parallel_context: ParallelContext::new(),
            async_context: AsyncContext::new(),
            performance_history: Arc::new(Mutex::new(PerformanceHistory::new())),
            config: HybridConfig::default(),
        }
    }

    /// Create with custom configuration
    pub fn with_config(config: HybridConfig) -> Self {
        Self {
            parallel_context: ParallelContext::new(),
            async_context: AsyncContext::new(),
            performance_history: Arc::new(Mutex::new(PerformanceHistory::new())),
            config,
        }
    }

    /// Choose execution strategy based on workload characteristics
    pub fn choose_strategy(&self, item_count: usize) -> ExecutionStrategy {
        let history = self
            .performance_history
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        history.recommend_strategy(item_count, &self.config)
    }

    fn record_sample(&self, strategy: ExecutionStrategy, duration: Duration, item_count: usize) {
        if item_count == 0 {
            return;
        }
        let mut history = self
            .performance_history
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        match strategy {
            ExecutionStrategy::Parallel => {
                history.record_parallel_sample(duration, item_count, self.config.history_window);
            }
            ExecutionStrategy::Async => {
                history.record_async_sample(duration, item_count, self.config.history_window);
            }
        }
    }

    /// Execute an iterator operation with hybrid processing
    pub fn execute_iter<T, F, R>(&self, items: Vec<T>, func: F) -> Result<Vec<R>, ExecutionError>
    where
        T: Send + 'static,
        F: Fn(T) -> R + Send + Sync + 'static,
        R: Send + 'static,
    {
        let item_count = items.len();
        let strategy = self.choose_strategy(item_count);

        let start = Instant::now();
        let result = match strategy {
            ExecutionStrategy::Parallel => self.parallel_context.execute_iter(items, func),
            // The hybrid context adapts CPU-bound work between the compute
            // pool and the caller; it does not move work to the blocking lane
            // as `AsyncContext::execute_iter` does for I/O-bound closures.
            ExecutionStrategy::Async => Ok(items.into_iter().map(func).collect()),
        };
        self.record_sample(strategy, start.elapsed(), item_count);

        result
    }

    /// Execute a filter operation with adaptive strategy selection, preserving input order.
    pub fn execute_filter<T, F>(
        &self,
        items: Vec<T>,
        predicate: F,
    ) -> Result<Vec<T>, ExecutionError>
    where
        T: Send + 'static,
        F: Fn(&T) -> bool + Send + Sync + 'static,
    {
        let item_count = items.len();
        let strategy = self.choose_strategy(item_count);

        let start = Instant::now();
        let result = match strategy {
            ExecutionStrategy::Parallel => self.parallel_context.execute_filter(items, predicate),
            ExecutionStrategy::Async => {
                Ok(items.into_iter().filter(|item| predicate(item)).collect())
            }
        };
        self.record_sample(strategy, start.elapsed(), item_count);

        result
    }

    /// Execute a reduction with adaptive strategy selection, preserving index order.
    pub fn execute_reduce<T, F>(&self, items: Vec<T>, func: F) -> Result<Option<T>, ExecutionError>
    where
        T: Send + 'static,
        F: Fn(T, T) -> T + Send + Sync + 'static,
    {
        let item_count = items.len();
        let strategy = self.choose_strategy(item_count);

        let start = Instant::now();
        let result = match strategy {
            ExecutionStrategy::Parallel => self.parallel_context.execute_reduce(items, func),
            ExecutionStrategy::Async => Ok(items.into_iter().reduce(func)),
        };
        self.record_sample(strategy, start.elapsed(), item_count);

        result
    }

    /// Execute a closure with the context
    pub fn execute<F, R>(&self, func: F) -> Result<R, ExecutionError>
    where
        F: FnOnce() -> R + Send,
        R: Send,
    {
        // Choose strategy and delegate
        let strategy = self.choose_strategy(1); // Single item
        match strategy {
            ExecutionStrategy::Parallel => self.parallel_context.execute(func),
            ExecutionStrategy::Async => self.async_context.execute(func),
        }
    }
}

impl ExecutionBase for HybridContext {
    fn context_type(&self) -> &'static str {
        "Hybrid"
    }
}

/// Helper function to chunk items
pub fn owned_chunks<T>(items: Vec<T>, chunk_size: usize) -> Vec<Vec<T>> {
    let chunk_size = chunk_size.max(1);
    let item_count = items.len();
    let mut remaining = item_count;
    let mut iter = items.into_iter();
    let mut chunks = Vec::with_capacity(item_count.div_ceil(chunk_size));

    while remaining > 0 {
        let take = remaining.min(chunk_size);
        chunks.push(iter.by_ref().take(take).collect());
        remaining -= take;
    }

    chunks
}
