//! One isolated test binary owns the process-wide Mnemosyne hooks.
#![cfg(all(feature = "mnemosyne", not(loom)))]

use moirai_scheduler::{ChaseLevDeque, DequeCapacity};
use std::{
    alloc::{GlobalAlloc, Layout, System},
    cell::Cell,
    ffi::c_void,
    sync::atomic::{AtomicIsize, AtomicUsize, Ordering::SeqCst},
};

#[derive(Debug, PartialEq, Eq)]
#[repr(align(128))]
struct Task(usize);

// Observe the owner thread only, outside tracing setup and thread creation.
// The endpoint Arc is created before measurement and survives the window.
struct Host;

#[global_allocator]
static HOST: Host = Host;

thread_local! {
    static CALLS: Cell<Option<usize>> = const { Cell::new(None) };
}

// SAFETY: all requests go to System unchanged. The counter uses only a
// constant-initialized, destructor-free TLS cell, even during thread teardown.
unsafe impl GlobalAlloc for Host {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = CALLS.try_with(|c| c.set(c.get().map(|n| n.wrapping_add(1))));
        // SAFETY: forward the caller's nonempty layout without alteration.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: alloc forwarded this allocation to System with this layout.
        unsafe { System.dealloc(ptr, layout) }
    }
}

// Three task generations and a state-only ZST ring each own a descriptor.
const EVENTS: usize = 3 * 3 + 2;
static ALLOC: AtomicUsize = AtomicUsize::new(0);
static FREE: AtomicUsize = AtomicUsize::new(0);
static SIZES: [AtomicUsize; EVENTS] = [const { AtomicUsize::new(0) }; EVENTS];
static STARTS: [AtomicUsize; EVENTS] = [const { AtomicUsize::new(0) }; EVENTS];
static ENDS: [AtomicUsize; EVENTS] = [const { AtomicUsize::new(0) }; EVENTS];

// Hooks cannot allocate, panic or dereference the observed addresses.
unsafe extern "C" fn allocated(ptr: *mut c_void, size: usize) {
    let i = ALLOC.fetch_add(1, SeqCst);
    if i < EVENTS {
        SIZES[i].store(size, SeqCst);
        STARTS[i].store(ptr.addr(), SeqCst);
    }
}

unsafe extern "C" fn freed(ptr: *mut c_void, _: usize) {
    if let Some(entry) = ENDS.get(FREE.fetch_add(1, SeqCst)) {
        entry.store(ptr.addr(), SeqCst);
    }
}

struct Hooks;

impl Drop for Hooks {
    fn drop(&mut self) {
        mnemosyne::register_alloc_hook(None);
        mnemosyne::register_free_hook(None);
    }
}

#[test]
fn generations_release_each_slot_and_state_buffer_through_mnemosyne() {
    let _trace = tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .with_test_writer()
            .without_time()
            .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
            .finish(),
    );
    let capacity = tracing::info_span!("arrange").in_scope(DequeCapacity::<Task>::minimum);
    let n = capacity.get();
    tracing::info_span!("act").in_scope(|| {
        mnemosyne::register_alloc_hook(Some(allocated));
        mnemosyne::register_free_hook(Some(freed));
        let _hooks = Hooks;
        let mut owner = ChaseLevDeque::<Task>::new(capacity);
        let thief = owner.stealer();
        CALLS.set(Some(0));
        // The ring reserves one spare slot. The nth push grows n to 2n.
        for i in 0..n {
            owner.push(Task(i));
        }
        assert_eq!(owner.capacity(), 2 * n);
        for i in (0..n).rev() {
            assert_eq!(owner.pop(), Some(Task(i)));
        }
        assert!(owner.shrink_to(capacity));
        assert_eq!(
            CALLS.take(),
            Some(0),
            "host allocations during growth and shrink"
        );
        assert_eq!(FREE.load(SeqCst), 6, "both retired generations");
        drop(owner);
        assert_eq!(FREE.load(SeqCst), 6, "stealer retains live storage");
        std::thread::spawn(move || drop(thief))
            .join()
            .expect("last endpoint releases storage on another thread");
        assert_eq!(FREE.load(SeqCst), 9);
        drop(ChaseLevDeque::<()>::new(DequeCapacity::minimum()));
    });
    tracing::info_span!("assert").in_scope(|| {
        assert_eq!(ALLOC.load(SeqCst), EVENTS);
        assert_eq!(FREE.load(SeqCst), EVENTS);
        let tasks = n * size_of::<Task>();
        let states = n * size_of::<AtomicIsize>();
        // The descriptor holds five words of ring metadata plus the
        // pointer and mask of the previous generation's region.
        let descriptor = 7 * size_of::<usize>();
        let mut expected = [
            tasks,
            states,
            2 * tasks,
            2 * states,
            tasks,
            states,
            states,
            descriptor,
            descriptor,
            descriptor,
            descriptor,
        ];
        let mut sizes = SIZES.each_ref().map(|v| v.load(SeqCst));
        let mut starts = STARTS.each_ref().map(|v| v.load(SeqCst));
        let mut ends = ENDS.each_ref().map(|v| v.load(SeqCst));
        for (&addr, &size) in starts.iter().zip(&sizes) {
            let alignment = if size >= tasks {
                align_of::<Task>()
            } else {
                align_of::<AtomicIsize>()
            };
            assert_ne!(addr, 0);
            assert_eq!(addr % alignment, 0);
        }
        sizes.sort_unstable();
        expected.sort_unstable();
        assert_eq!(sizes, expected);
        starts.sort_unstable();
        ends.sort_unstable();
        assert_eq!(starts, ends);
    });
}
