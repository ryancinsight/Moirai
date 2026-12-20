//! Loom model of unified `ConnectionPool` reservation and wakeup accounting.
//!
//! `ConnectionPool` keeps `(active, reserved)` behind a single `state` mutex,
//! so `add_connection_reserved` converts a reservation into an active entry
//! atomically without exposing a transient double count to `try_reserve` or
//! `acquire`.
//!
//! Run with:
//! `RUSTFLAGS="--cfg loom" cargo nextest run -p moirai-async --test loom_connection_pool --release`

#![cfg(loom)]

use loom::sync::atomic::{AtomicBool, Ordering};
use loom::sync::{Arc, Mutex};
use loom::thread;

const CAPACITY: usize = 2;

struct PoolModel {
    state: Mutex<(usize, usize)>,
    registered: Mutex<bool>,
    notified: AtomicBool,
}

impl PoolModel {
    fn new(active: usize, reserved: usize) -> Self {
        Self {
            state: Mutex::new((active, reserved)),
            registered: Mutex::new(false),
            notified: AtomicBool::new(false),
        }
    }

    fn try_reserve(&self) -> bool {
        let mut state = self.state.lock().unwrap();
        let total = state.0 + state.1;
        assert!(total <= CAPACITY, "pool exceeded capacity: {total}");
        if total < CAPACITY {
            state.1 += 1;
            true
        } else {
            false
        }
    }

    fn add_connection_reserved(&self) {
        let mut state = self.state.lock().unwrap();
        assert!(state.1 > 0, "reserved count underflowed on commit");
        state.0 += 1;
        state.1 -= 1;
        assert!(state.0 + state.1 <= CAPACITY, "atomic commit over-admitted");
    }

    fn remove_connection(&self) {
        {
            let mut state = self.state.lock().unwrap();
            assert!(state.0 > 0, "active count underflowed on remove");
            state.0 -= 1;
        }
        if *self.registered.lock().unwrap() {
            self.notified.store(true, Ordering::Release);
        }
    }

    fn cancel_reservation(&self) {
        {
            let mut state = self.state.lock().unwrap();
            assert!(state.1 > 0, "reserved count underflowed on cancel");
            state.1 -= 1;
        }
        if *self.registered.lock().unwrap() {
            self.notified.store(true, Ordering::Release);
        }
    }

    fn acquire_once(&self) -> bool {
        if self.try_reserve() {
            return true;
        }
        *self.registered.lock().unwrap() = true;
        self.try_reserve()
    }
}

#[test]
fn reservation_accounting_preserves_capacity_and_pairing() {
    let mut builder = loom::model::Builder::new();
    builder.preemption_bound = Some(4);
    builder.check(|| {
        let model = Arc::new(PoolModel::new(0, 1));
        let m1 = Arc::clone(&model);
        let t1 = thread::spawn(move || usize::from(m1.try_reserve()));
        let m2 = Arc::clone(&model);
        let t2 = thread::spawn(move || usize::from(m2.try_reserve()));
        let m3 = Arc::clone(&model);
        let t3 = thread::spawn(move || m3.cancel_reservation());

        let granted = t1.join().unwrap() + t2.join().unwrap();
        t3.join().unwrap();
        let (active, reserved) = *model.state.lock().unwrap();
        assert_eq!(active, 0);
        assert_eq!(reserved, granted);
        assert!(reserved <= CAPACITY);
    });
}

#[test]
fn atomic_commit_racing_remove_never_loses_wakeup() {
    let mut builder = loom::model::Builder::new();
    builder.preemption_bound = Some(4);
    builder.check(|| {
        // Exact #786 reopen setup: max = 2, active = 1, reserved = 1.
        let model = Arc::new(PoolModel::new(1, 1));
        let m_commit = Arc::clone(&model);
        let t_commit = thread::spawn(move || m_commit.add_connection_reserved());
        let m_remove = Arc::clone(&model);
        let t_remove = thread::spawn(move || m_remove.remove_connection());
        let m_acquire = Arc::clone(&model);
        let t_acquire = thread::spawn(move || m_acquire.acquire_once());

        let admitted = t_acquire.join().unwrap();
        t_commit.join().unwrap();
        t_remove.join().unwrap();
        if !admitted {
            assert!(
                model.notified.load(Ordering::Acquire),
                "parked acquirer lost its wakeup"
            );
            assert!(
                model.try_reserve(),
                "woken acquirer was rejected with a free slot"
            );
        }
        let (active, reserved) = *model.state.lock().unwrap();
        assert_eq!(active, 1);
        assert_eq!(reserved, 1);
    });
}
