//! Paired ResultCell diagnostics. Build via qualify.sh.
//! The same binary exercises the PR base and candidate in alternating order.
//! Only the handoff is counted. Waker::noop and current() are prepared first.
use std::{
    alloc::{GlobalAlloc, Layout, System},
    hint::black_box,
    sync::atomic::{AtomicU8, AtomicUsize, Ordering::Relaxed},
    task::Waker,
    thread::{Thread, current},
    time::Instant,
};
struct Count;
static CALLS: AtomicUsize = AtomicUsize::new(0);
static BYTES: AtomicUsize = AtomicUsize::new(0);
fn record(n: usize) {
    CALLS.fetch_add(1, Relaxed);
    BYTES.fetch_add(n, Relaxed);
}
// SAFETY: forward the original allocation contract to System. The only
// instrumentation is two non-allocating atomic counters.
unsafe impl GlobalAlloc for Count {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        record(l.size());
        // SAFETY: forward the caller’s pointer and layout contract unchanged.
        unsafe { System.alloc(l) }
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        record(l.size());
        // SAFETY: forward the caller’s pointer and layout contract unchanged.
        unsafe { System.alloc_zeroed(l) }
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
        record(n);
        // SAFETY: forward the caller’s pointer and layout contract unchanged.
        unsafe { System.realloc(p, l, n) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        // SAFETY: forward the caller’s pointer and layout contract unchanged.
        unsafe { System.dealloc(p, l) }
    }
}
#[global_allocator]
static COUNT: Count = Count;
#[derive(Clone)]
enum TaskWaiter {
    Thread(Thread),
    Waker(Waker),
}
macro_rules! variant {
    ($name:ident,$lib:ident) => {
        mod $name {
            use super::*;
            use $lib::{CacheAligned, ResultCell, Waiter};
            impl Waiter for TaskWaiter {
                const REPLACE_ON_REPEAT: bool = true;
                fn wake(self) {
                    match self {
                        Self::Thread(t) => t.unpark(),
                        Self::Waker(w) => w.wake(),
                    }
                }
            }
            type Aligned = ResultCell<u64, TaskWaiter, CacheAligned<AtomicU8>>;
            type Packed = ResultCell<u64, Waker>;
            pub fn layout() -> [usize; 4] {
                [
                    size_of::<Packed>(),
                    align_of::<Packed>(),
                    size_of::<Aligned>(),
                    align_of::<Aligned>(),
                ]
            }
            pub fn batch(n: usize) -> Vec<Packed> {
                let cells: Vec<Packed> = (0..n).map(|_| Packed::new()).collect();
                for cell in &cells {
                    // SAFETY: the only consumer registers before lending the batch.
                    unsafe { cell.register(Waker::noop()) };
                }
                cells
            }
            pub fn publish(cells: &[Packed]) {
                for (i, cell) in cells.iter().enumerate() {
                    cell.complete(i as u64);
                }
            }
            pub fn consume(cells: &[Packed]) {
                for (i, cell) in cells.iter().enumerate() {
                    loop {
                        if let Some(value) = cell.try_take_observed_ready() {
                            assert_eq!(value, i as u64);
                            break;
                        }
                        std::hint::spin_loop();
                    }
                }
            }

            #[inline(never)]
            pub fn run<const MODE: u8>(n: u64, w: &Waker, t: &Thread) {
                for i in 0..n {
                    // SAFETY: all registrations and removals below are serialized
                    // on this thread. Neither waiter re-enters registration.
                    if MODE >= 4 {
                        let c = Aligned::new();
                        let c = black_box(&c);
                        if MODE == 4 {
                            unsafe { c.register_owned(TaskWaiter::Waker(w.clone())) }
                        }
                        if MODE == 5 {
                            unsafe { c.register_owned(TaskWaiter::Thread(t.clone())) }
                        }
                        c.complete(black_box(i));
                        assert_eq!(black_box(c.try_take_ready()), Some(i));
                    } else {
                        let c = Packed::new();
                        let c = black_box(&c);
                        if MODE > 0 {
                            unsafe { c.register(w) }
                        }
                        if MODE == 2 {
                            unsafe { c.register(w) }
                        }
                        if MODE == 3 {
                            drop(unsafe { c.take_waiter() }.unwrap())
                        }
                        c.complete(black_box(i));
                        assert_eq!(black_box(c.try_take_ready()), Some(i));
                    }
                }
            }
        }
    };
}
variant!(before, baseline);
variant!(after, patched);
fn pair<const MODE: u8>(label: &str) {
    let w = black_box(Waker::noop());
    let t = current();
    let funcs: [fn(u64, &Waker, &Thread); 2] = [before::run::<MODE>, after::run::<MODE>];
    for f in funcs {
        f(25000, w, &t)
    }
    let mut samples = [[0_u128; 41]; 2];
    for round in 0..41 {
        for j in 0..2 {
            let k = (j + round) % 2;
            let f = funcs[k];
            let n = 100000;
            let calls = CALLS.load(Relaxed);
            let bytes = BYTES.load(Relaxed);
            let start = Instant::now();
            f(n, w, &t);
            let ns = start.elapsed().as_nanos();
            let ac = CALLS.load(Relaxed) - calls;
            let b = BYTES.load(Relaxed) - bytes;
            assert_eq!((ac, b), (0, 0), "{label} allocated at round {round}");
            samples[k][round] = ns;
        }
    }
    for set in &mut samples {
        set.sort_unstable();
    }
    let [base, head] = samples.map(|set| set[20] as f64 / 100_000.0);
    println!(
        "{label}: base {base:.3} ns, head {head:.3} ns, delta {:+.2}%, zero allocations",
        100.0 * (head / base - 1.0)
    );
}
fn main() {
    eprintln!(
        "baseline {:?}, patched {:?} (packed size/align, aligned size/align)",
        before::layout(),
        after::layout()
    );
    assert_eq!(before::layout(), after::layout());
    pair::<0>("empty");
    pair::<1>("waker");
    pair::<2>("replace");
    pair::<3>("remove");
    pair::<4>("aligned_waker");
    pair::<5>("aligned_thread");
    cross_thread();
}

// A single pair of threads alternates between baseline and candidate. Exclude
// construction, registration, thread setup and teardown. The two measured
// rendezvous are amortized over N handoffs. This measures throughput per cell.
fn cross_thread() {
    const N: usize = 8192;
    const ROUNDS: usize = 42;
    let base = before::batch(N * ROUNDS);
    let head = after::batch(N * ROUNDS);
    let gate = std::sync::Barrier::new(2);
    let mut samples = [[0_u128; ROUNDS - 1]; 2];
    std::thread::scope(|scope| {
        scope.spawn(|| {
            gate.wait();
            for round in 0..ROUNDS {
                let range = round * N..(round + 1) * N;
                for j in 0..2 {
                    gate.wait();
                    if (round + j) % 2 == 0 {
                        before::publish(&base[range.clone()]);
                    } else {
                        after::publish(&head[range.clone()]);
                    }
                    gate.wait();
                }
            }
            gate.wait();
        });
        gate.wait();
        for round in 0..ROUNDS {
            let range = round * N..(round + 1) * N;
            for j in 0..2 {
                let k = (round + j) % 2;
                let calls = CALLS.load(Relaxed);
                let bytes = BYTES.load(Relaxed);
                let start = Instant::now();
                gate.wait();
                if k == 0 {
                    before::consume(&base[range.clone()]);
                } else {
                    after::consume(&head[range.clone()]);
                }
                gate.wait();
                let ns = start.elapsed().as_nanos();
                if round > 0 {
                    assert_eq!(CALLS.load(Relaxed), calls, "cross-thread handoff allocated");
                    assert_eq!(BYTES.load(Relaxed), bytes);
                    samples[k][round - 1] = ns;
                }
            }
        }
        gate.wait();
    });
    let [base, head] = samples.map(|mut set| {
        set.sort_unstable();
        set[20] as f64 / N as f64
    });
    println!(
        "cross_thread_batch: base {base:.3} ns, head {head:.3} ns, delta {:+.2}%, zero allocations",
        100.0 * (head / base - 1.0)
    );
}
