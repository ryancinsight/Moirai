//! Worker-thread fanout of pending PAL timers, measured from the kernel's
//! own thread list.
//!
//! This file holds a single test so the process runs no other test thread
//! that could start or stop while the count is taken.
#![cfg(all(target_os = "linux", not(loom)))]

use std::future::Future;
use std::pin::Pin;
use std::task::{Context, Poll, Waker};
use std::time::Duration;

const PENDING_TIMERS: usize = 256;

fn live_threads() -> usize {
    std::fs::read_dir("/proc/self/task")
        .expect("Linux exposes the process thread list")
        .count()
}

#[test]
fn pending_pal_timers_share_one_driver_thread() {
    let before = live_threads();
    let mut context = Context::from_waker(Waker::noop());
    let mut timers: Vec<Pin<Box<moirai_pal::timer::Timer>>> = (0..PENDING_TIMERS)
        .map(|_| Box::pin(moirai_pal::timer::sleep(Duration::from_secs(60))))
        .collect();
    for timer in &mut timers {
        assert!(matches!(timer.as_mut().poll(&mut context), Poll::Pending));
    }
    let during = live_threads();
    let added = during.saturating_sub(before);
    eprintln!("{PENDING_TIMERS} pending PAL timers added {added} threads ({before} -> {during})");
    assert!(
        added <= 1,
        "{PENDING_TIMERS} pending timers must share one driver thread, but added {added}"
    );
    drop(timers);
}
