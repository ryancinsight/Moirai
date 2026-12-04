//! Allocation-stable wake routing for retained future slots.

use core::mem::size_of;
use core::ptr::NonNull;
use core::task::{RawWaker, RawWakerVTable, Waker};
use std::sync::{Arc, OnceLock};

use futures_util::task::AtomicWaker;

mod ready_bits;

use ready_bits::ReadyBits;

/// A bounded ready bitset, stable slot tokens, and the parent stream waker.
pub(super) struct WakeBlock {
    ready: ReadyBits,
    parent: ParentWaker,
    tokens: OnceLock<Box<[WakeToken]>>,
}

enum ParentWaker {
    Root(AtomicWaker),
    Shared(Arc<WakeBlock>),
}

impl WakeBlock {
    pub(super) fn new_root(slot_count: usize) -> Arc<Self> {
        Self::new(slot_count, ParentWaker::Root(AtomicWaker::new()))
    }

    pub(super) fn new_child(slot_count: usize, root: Arc<Self>) -> Arc<Self> {
        Self::new(slot_count, ParentWaker::Shared(root))
    }

    fn new(slot_count: usize, parent: ParentWaker) -> Arc<Self> {
        let block = Arc::new(Self {
            ready: ReadyBits::new(slot_count),
            parent,
            tokens: OnceLock::new(),
        });
        let mut tokens = Box::<[WakeToken]>::new_uninit_slice(slot_count);
        let raw_owner = Arc::into_raw(Arc::clone(&block));
        let owner = NonNull::new(raw_owner.cast_mut())
            .expect("invariant: Arc allocation pointer is non-null");
        for token in &mut tokens {
            token.write(WakeToken { owner });
        }
        // SAFETY: the loop writes every token exactly once before this slice
        // is exposed.
        let tokens = unsafe { tokens.assume_init() };
        let initialized = block.tokens.set(tokens).is_ok();
        // SAFETY: `raw_owner` was produced by the matching `Arc::into_raw`
        // above. Token construction is complete, so this temporary count is no
        // longer needed.
        unsafe { drop(Arc::from_raw(raw_owner)) };
        assert!(
            initialized,
            "invariant: wake tokens initialize exactly once"
        );
        block
    }

    pub(super) fn waker(block: &Arc<Self>, index: usize) -> Waker {
        let token = block
            .tokens
            .get()
            .expect("invariant: retained wake tokens are initialized")
            .get(index)
            .expect("invariant: retained wake token index is in bounds");
        debug_assert!(core::ptr::eq(
            token.owner.as_ptr().cast_const(),
            Arc::as_ptr(block)
        ));
        let raw_owner = Arc::into_raw(Arc::clone(block));
        debug_assert!(core::ptr::eq(token.owner.as_ptr().cast_const(), raw_owner));
        let data = NonNull::from(token).cast::<()>().as_ptr().cast_const();
        let raw = RawWaker::new(data, &WAKE_VTABLE);
        // SAFETY: `raw` carries the strong owner count created by
        // `Arc::into_raw`, and `WAKE_VTABLE` preserves that ownership contract
        // across clone, wake, and drop.
        unsafe { Waker::from_raw(raw) }
    }

    pub(super) fn register(&self, waker: &core::task::Waker) {
        match &self.parent {
            ParentWaker::Root(parent) => parent.register(waker),
            ParentWaker::Shared(root) => root.register(waker),
        }
    }

    pub(super) fn take_parent(&self) -> Option<Waker> {
        match &self.parent {
            ParentWaker::Root(parent) => parent.take(),
            ParentWaker::Shared(_) => None,
        }
    }

    pub(super) fn mark_ready(&self, index: usize) {
        self.set(index);
        match &self.parent {
            ParentWaker::Root(parent) => parent.wake(),
            ParentWaker::Shared(root) => root.wake_parent(),
        }
    }

    fn wake_parent(&self) {
        match &self.parent {
            ParentWaker::Root(parent) => parent.wake(),
            ParentWaker::Shared(root) => root.wake_parent(),
        }
    }

    pub(super) fn set(&self, index: usize) {
        self.ready.set(index);
    }

    pub(super) fn take_one(&self, cursor: &mut usize) -> Option<usize> {
        self.ready.take_one(cursor)
    }
}

/// Stable wake identity stored in its owning [`WakeBlock`].
struct WakeToken {
    owner: NonNull<WakeBlock>,
}

impl WakeToken {
    fn mark_ready(&self, owner: &WakeBlock) {
        let tokens = owner
            .tokens
            .get()
            .expect("invariant: retained wake tokens are initialized");
        // Each exposed token lies within this owner's immutable token array.
        // Its element address therefore identifies its slot.
        let offset = core::ptr::from_ref(self).addr() - tokens.as_ptr().addr();
        owner.mark_ready(offset / size_of::<Self>());
    }
}

#[cfg(test)]
pub(super) const WAKE_TOKEN_BYTES: usize = core::mem::size_of::<WakeToken>();

// SAFETY: `owner` comes from `Arc::into_raw` on this stable allocation. Every
// exposed raw waker owns a strong count on that same allocation, so the token
// cannot outlive or race destruction of its owner.
unsafe impl Send for WakeToken {}

// SAFETY: `owner` is immutable after unique construction. Shared
// access reaches only atomic ready words and `AtomicWaker` synchronization.
unsafe impl Sync for WakeToken {}

struct OwnedWakeBlock(NonNull<WakeBlock>);

impl Drop for OwnedWakeBlock {
    fn drop(&mut self) {
        // SAFETY: this guard represents exactly one strong count acquired for
        // a consuming raw-waker callback.
        unsafe { Arc::decrement_strong_count(self.0.as_ptr()) };
    }
}

unsafe fn clone_waker(data: *const ()) -> RawWaker {
    // SAFETY: the callback receives the stable token pointer from `waker`; the
    // source raw waker keeps its containing block alive throughout this call.
    let token = unsafe { &*data.cast::<WakeToken>() };
    // SAFETY: the source raw waker proves the owner's strong count is nonzero.
    // The returned raw waker owns this additional count.
    unsafe { Arc::increment_strong_count(token.owner.as_ptr()) };
    RawWaker::new(data, &WAKE_VTABLE)
}

unsafe fn wake(data: *const ()) {
    // SAFETY: the callback receives the stable token pointer from `waker` and
    // owns one strong count on its containing block.
    let token = unsafe { &*data.cast::<WakeToken>() };
    let owner = token.owner;
    let _owned = OwnedWakeBlock(owner);
    // SAFETY: `_owned` keeps the allocation alive through readiness
    // publication and any parent wake it triggers.
    token.mark_ready(unsafe { owner.as_ref() });
}

unsafe fn wake_by_ref(data: *const ()) {
    // SAFETY: the borrowed raw waker keeps the containing block alive for this
    // callback and its token pointer is stable within that block.
    let token = unsafe { &*data.cast::<WakeToken>() };
    // SAFETY: the caller's raw waker retains ownership through this borrowed
    // callback, so the block remains alive through parent notification.
    token.mark_ready(unsafe { token.owner.as_ref() });
}

unsafe fn drop_waker(data: *const ()) {
    // SAFETY: the callback receives the stable token pointer from `waker`; its
    // raw waker owns exactly one strong count on the containing block.
    let token = unsafe { &*data.cast::<WakeToken>() };
    // SAFETY: consuming this raw waker releases its one owned strong count and
    // does not access the token afterward.
    unsafe { Arc::decrement_strong_count(token.owner.as_ptr()) };
}

const WAKE_VTABLE: RawWakerVTable = RawWakerVTable::new(clone_waker, wake, wake_by_ref, drop_waker);
