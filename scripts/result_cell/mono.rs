//! Compile without optimization so inlining cannot hide type instantiations.
use patched::ResultCell;
use std::task::Waker;

pub fn complete_three(
    a: &ResultCell<u32, Waker>,
    b: &ResultCell<u64, Waker>,
    c: &ResultCell<[u64; 32], Waker>,
) {
    a.complete(1);
    b.complete(2);
    c.complete([3; 32]);
}
