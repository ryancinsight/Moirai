//! Spawn many distinct closure and future types.
//!
//! Each closure and each `async` block below is its own type, so every spawn
//! surface instantiates its per-type code once per call site. Building this
//! example with `cargo llvm-lines` measures how much code each new spawned
//! type costs; the program itself checks that every task returns its value.

extern crate moirai;

use moirai::Moirai;

/// Spawn eight distinct closures through `spawn`, each returning `$ty`.
macro_rules! spawn_closures {
    ($runtime:ident, $spawn:ident, $ty:ty) => {{
        let handles = [
            $runtime.$spawn(|| 1 as $ty),
            $runtime.$spawn(|| 2 as $ty),
            $runtime.$spawn(|| 3 as $ty),
            $runtime.$spawn(|| 4 as $ty),
            $runtime.$spawn(|| 5 as $ty),
            $runtime.$spawn(|| 6 as $ty),
            $runtime.$spawn(|| 7 as $ty),
            $runtime.$spawn(|| 8 as $ty),
        ];
        handles
            .into_iter()
            .map(|handle| handle.join().expect("join").expect("task") as u64)
            .sum::<u64>()
    }};
}

/// Spawn eight distinct `async` blocks, each resolving to `$ty`.
macro_rules! spawn_futures {
    ($runtime:ident, $ty:ty) => {{
        let handles = [
            $runtime.spawn_async(async { 1 as $ty }),
            $runtime.spawn_async(async { 2 as $ty }),
            $runtime.spawn_async(async { 3 as $ty }),
            $runtime.spawn_async(async { 4 as $ty }),
            $runtime.spawn_async(async { 5 as $ty }),
            $runtime.spawn_async(async { 6 as $ty }),
            $runtime.spawn_async(async { 7 as $ty }),
            $runtime.spawn_async(async { 8 as $ty }),
        ];
        handles
            .into_iter()
            .map(|handle| handle.join().expect("join").expect("task") as u64)
            .sum::<u64>()
    }};
}

fn main() {
    let runtime = Moirai::new().expect("failed to create Moirai runtime");

    let compute = spawn_closures!(runtime, spawn_fn, u64) + spawn_closures!(runtime, spawn_fn, u8);
    let blocking = spawn_closures!(runtime, spawn_blocking, u32);
    let futures = spawn_futures!(runtime, u64) + spawn_futures!(runtime, u16);

    assert_eq!(compute, 72);
    assert_eq!(blocking, 36);
    assert_eq!(futures, 72);
    println!("compute={compute} blocking={blocking} futures={futures}");
}
