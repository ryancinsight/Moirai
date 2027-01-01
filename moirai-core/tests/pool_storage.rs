//! One isolated process owns the Mnemosyne hooks. The default host is System.
#![cfg(all(feature = "mnemosyne", not(loom)))]

use moirai_core::{
    memory::MemoryPool,
    pool::{GlobalPool, LockFreeStack},
};
use std::{
    ffi::c_void,
    sync::atomic::{AtomicUsize, Ordering::SeqCst},
};

#[derive(Default, Debug)]
#[repr(align(256))]
struct Payload(usize);

static DROPS: AtomicUsize = AtomicUsize::new(0);
impl Drop for Payload {
    fn drop(&mut self) {
        DROPS.fetch_add(1, SeqCst);
    }
}

const COUNT: usize = 3;
static ALLOCS: AtomicUsize = AtomicUsize::new(0);
static FREES: AtomicUsize = AtomicUsize::new(0);
static START: [AtomicUsize; COUNT] = [const { AtomicUsize::new(0) }; COUNT];
static END: [AtomicUsize; COUNT] = [const { AtomicUsize::new(0) }; COUNT];

// Hooks only record addresses and never touch payloads or allocate.
unsafe extern "C" fn allocated(ptr: *mut c_void, _: usize) {
    if let Some(slot) = START.get(ALLOCS.fetch_add(1, SeqCst)) {
        slot.store(ptr.addr(), SeqCst);
    }
}
unsafe extern "C" fn freed(ptr: *mut c_void, _: usize) {
    if let Some(slot) = END.get(FREES.fetch_add(1, SeqCst)) {
        slot.store(ptr.addr(), SeqCst);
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
fn one_region_per_nonempty_pool_returns_to_its_owner() {
    let _trace = tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .with_test_writer()
            .without_time()
            .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
            .finish(),
    );
    let hooks = tracing::info_span!("arrange").in_scope(|| {
        mnemosyne::register_alloc_hook(Some(allocated));
        mnemosyne::register_free_hook(Some(freed));
        Hooks
    });
    tracing::info_span!("act").in_scope(|| {
        assert!(
            std::panic::catch_unwind(|| LockFreeStack::<()>::with_capacity(u32::MAX as usize))
                .is_err()
        );
        let empty = LockFreeStack::<()>::with_capacity(0);
        assert_eq!(empty.push(()), Err(()));
        assert_eq!(ALLOCS.load(SeqCst), 0);
        let stack = LockFreeStack::with_capacity(2);
        let memory = MemoryPool::<()>::new(1);
        let global = GlobalPool::<usize>::new(3);
        stack.push(Payload(17)).expect("first slot");
        stack.push(Payload(29)).expect("second slot");
        assert_eq!(stack.push(Payload(41)).expect_err("full stack").0, 41);
        memory.deallocate(());
        assert_eq!(memory.size(), 1);
        memory.allocate();
        assert_eq!(memory.size(), 0);
        global.put(53);
        assert_eq!(global.get(), 53);
        std::thread::spawn(move || {
            assert_eq!(stack.pop().expect("second payload").0, 29);
            let outcome = std::panic::catch_unwind(move || {
                let _owned = stack;
                panic!("unwind while owning the remaining payload");
            });
            assert!(outcome.is_err());
        })
        .join()
        .expect("remote owner joins");
    });
    drop(hooks);
    tracing::info_span!("assert").in_scope(|| {
        assert_eq!(DROPS.load(SeqCst), 3);
        assert_eq!(ALLOCS.load(SeqCst), COUNT);
        assert_eq!(FREES.load(SeqCst), COUNT);
        let mut starts = START.each_ref().map(|a| a.load(SeqCst));
        assert_eq!(starts[0] % align_of::<Payload>(), 0);
        let mut ends = END.each_ref().map(|a| a.load(SeqCst));
        starts.sort_unstable();
        ends.sort_unstable();
        assert!(starts[0] != 0 && starts.windows(2).all(|pair| pair[0] != pair[1]));
        assert_eq!(starts, ends);
    });
}

// Moving the owning handle never relocates even a !Unpin payload.
static_assertions::assert_impl_all!(LockFreeStack<std::marker::PhantomPinned>: Unpin);
static_assertions::assert_impl_all!(MemoryPool<std::marker::PhantomPinned>: Unpin);
static_assertions::assert_impl_all!(GlobalPool<std::marker::PhantomPinned>: Unpin);
