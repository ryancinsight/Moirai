//! Loom model of `moirai_async::sync::Mutex`'s 3-state `AtomicU8` fast path
//! and wait-free waiter-queue promotion (`moirai-async/src/sync/mutex.rs`).
//! Run: `RUSTFLAGS="--cfg loom" cargo test --locked -p moirai-async --test loom_async_mutex --release`

#![cfg(loom)]

use loom::cell::UnsafeCell;
use loom::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use loom::sync::{Arc, Mutex as LoomMutex};
use loom::thread;
use std::collections::VecDeque;

const UNLOCKED: u8 = 0;
const LOCKED: u8 = 1;
const LOCKED_WITH_WAITERS: u8 = 2;

struct WaiterQueue {
    entries: VecDeque<(u64, bool, Arc<AtomicBool>)>,
    next_id: u64,
}

struct ModelMutex {
    data: UnsafeCell<usize>,
    lock_state: AtomicU8,
    waiters: LoomMutex<WaiterQueue>,
}

impl ModelMutex {
    fn new(val: usize) -> Self {
        Self {
            data: UnsafeCell::new(val),
            lock_state: AtomicU8::new(UNLOCKED),
            waiters: LoomMutex::new(WaiterQueue {
                entries: VecDeque::new(),
                next_id: 0,
            }),
        }
    }

    fn try_lock(&self) -> bool {
        self.lock_state
            .compare_exchange(UNLOCKED, LOCKED, Ordering::Acquire, Ordering::Relaxed)
            .is_ok()
    }

    fn release_locked(&self, q: &mut WaiterQueue) -> Option<Arc<AtomicBool>> {
        let waker = q.entries.iter_mut().find(|e| !e.1).map(|e| {
            e.1 = true;
            Arc::clone(&e.2)
        });
        if waker.is_none() {
            self.lock_state.store(UNLOCKED, Ordering::Release);
        }
        waker
    }

    fn release(&self) {
        if self
            .lock_state
            .compare_exchange(LOCKED, UNLOCKED, Ordering::Release, Ordering::Relaxed)
            .is_ok()
        {
            return;
        }
        let waker = self.release_locked(&mut self.waiters.lock().unwrap());
        if let Some(w) = waker {
            w.store(true, Ordering::Release);
        }
    }

    fn poll_lock(&self, id: &mut Option<u64>, woken: &Arc<AtomicBool>) -> bool {
        if id.is_none() && self.try_lock() {
            return true;
        }
        let mut q = self.waiters.lock().unwrap();
        if let Some(wid) = *id {
            match q.entries.iter().position(|e| e.0 == wid) {
                Some(i) if q.entries[i].1 => {
                    q.entries.remove(i);
                    if q.entries.is_empty() {
                        self.lock_state.store(LOCKED, Ordering::Relaxed);
                    }
                    *id = None;
                    return true;
                }
                Some(_) => return false,
                None => *id = None,
            }
        }
        if self.lock_state.load(Ordering::Relaxed) != LOCKED_WITH_WAITERS
            && self.lock_state.swap(LOCKED_WITH_WAITERS, Ordering::Acquire) == UNLOCKED
        {
            if q.entries.is_empty() {
                self.lock_state.store(LOCKED, Ordering::Relaxed);
            }
            return true;
        }
        let wid = q.next_id;
        q.next_id += 1;
        q.entries.push_back((wid, false, Arc::clone(woken)));
        *id = Some(wid);
        false
    }

    fn drop_waiter(&self, id: Option<u64>) {
        if let Some(wid) = id {
            let waker = {
                let mut q = self.waiters.lock().unwrap();
                let was_granted = q
                    .entries
                    .iter()
                    .position(|e| e.0 == wid)
                    .is_some_and(|i| q.entries.remove(i).expect("checked").1);
                if was_granted {
                    self.release_locked(&mut q)
                } else {
                    if q.entries.is_empty() {
                        let _ = self.lock_state.compare_exchange(
                            LOCKED_WITH_WAITERS,
                            LOCKED,
                            Ordering::Relaxed,
                            Ordering::Relaxed,
                        );
                    }
                    None
                }
            };
            if let Some(w) = waker {
                w.store(true, Ordering::Release);
            }
        }
    }
}

#[test]
fn try_lock_and_lock_enforce_mutual_exclusion() {
    loom::model(|| {
        let m = Arc::new(ModelMutex::new(0));
        let (m1, m2) = (Arc::clone(&m), Arc::clone(&m));
        let t1 = thread::spawn(move || {
            let ok = m1.try_lock();
            if ok {
                // SAFETY: exclusive ownership proven by `try_lock`.
                m1.data.with_mut(|p| unsafe { *p += 1 });
                m1.release();
            }
            ok
        });
        let t2 = thread::spawn(move || {
            let (mut id, woken) = (None, Arc::new(AtomicBool::new(false)));
            let ok = m2.poll_lock(&mut id, &woken);
            if ok {
                // SAFETY: exclusive ownership proven by `poll_lock`.
                m2.data.with_mut(|p| unsafe { *p += 10 });
                m2.release();
            } else {
                m2.drop_waiter(id);
            }
            ok
        });
        let (a1, a2) = (t1.join().unwrap(), t2.join().unwrap());
        assert!(a1 || a2);
        let expected = usize::from(a1) + 10 * usize::from(a2);
        // SAFETY: both worker threads have joined.
        m.data.with(|p| assert_eq!(unsafe { *p }, expected));
        assert_eq!(m.lock_state.load(Ordering::Acquire), UNLOCKED);
    });
}

#[test]
fn fast_release_racing_with_waiter_promotion_loses_no_wakeup() {
    loom::model(|| {
        let m = Arc::new(ModelMutex::new(0));
        assert!(m.try_lock());
        let (m_rel, m_wait) = (Arc::clone(&m), Arc::clone(&m));
        let rel = thread::spawn(move || {
            // SAFETY: main transferred lock ownership before spawning `rel`.
            m_rel.data.with_mut(|p| unsafe { *p = 7 });
            m_rel.release();
        });
        let wait = thread::spawn(move || {
            let (mut id, woken) = (None, Arc::new(AtomicBool::new(false)));
            if m_wait.poll_lock(&mut id, &woken) {
                // SAFETY: exclusive ownership proven by `poll_lock`.
                m_wait.data.with(|p| assert_eq!(unsafe { *p }, 7));
                m_wait.release();
                (true, id, woken)
            } else {
                (false, id, woken)
            }
        });
        rel.join().unwrap();
        let (acquired, mut id, woken) = wait.join().unwrap();
        if !acquired {
            assert!(
                woken.load(Ordering::Acquire),
                "parked waiter must be woken after release"
            );
            assert!(m.poll_lock(&mut id, &woken));
            assert_eq!(m.lock_state.load(Ordering::Relaxed), LOCKED);
            // SAFETY: exclusive ownership proven by `poll_lock`.
            m.data.with(|p| assert_eq!(unsafe { *p }, 7));
            m.release();
        }
        assert_eq!(m.lock_state.load(Ordering::Acquire), UNLOCKED);
    });
}

#[test]
fn dropping_granted_waiter_hands_off_data_to_second_waiter() {
    loom::model(|| {
        let m = Arc::new(ModelMutex::new(0));
        assert!(m.try_lock());
        let (mut id1, w1) = (None, Arc::new(AtomicBool::new(false)));
        let (mut id2, w2) = (None, Arc::new(AtomicBool::new(false)));
        assert!(!m.poll_lock(&mut id1, &w1));
        assert!(!m.poll_lock(&mut id2, &w2));
        let (m_rel, m_drop) = (Arc::clone(&m), Arc::clone(&m));
        let rel = thread::spawn(move || {
            // SAFETY: main holds the lock across waiter setup and delegates release.
            m_rel.data.with_mut(|p| unsafe { *p = 11 });
            m_rel.release();
        });
        let drop1 = thread::spawn(move || m_drop.drop_waiter(id1));
        rel.join().unwrap();
        drop1.join().unwrap();
        assert!(w2.load(Ordering::Acquire));
        assert!(m.poll_lock(&mut id2, &w2));
        assert_eq!(m.lock_state.load(Ordering::Relaxed), LOCKED);
        // SAFETY: exclusive ownership transferred via `waiters` hand-off.
        m.data.with(|p| assert_eq!(unsafe { *p }, 11));
        m.release();
        assert_eq!(m.lock_state.load(Ordering::Acquire), UNLOCKED);
    });
}

#[test]
fn dropping_sole_granted_waiter_publishes_data_via_unlock_store() {
    loom::model(|| {
        let m = Arc::new(ModelMutex::new(0));
        assert!(m.try_lock());
        let (mut id, w) = (None, Arc::new(AtomicBool::new(false)));
        assert!(!m.poll_lock(&mut id, &w));
        let (m_rel, m_drop, m_acq) = (Arc::clone(&m), Arc::clone(&m), Arc::clone(&m));
        let rel = thread::spawn(move || {
            // SAFETY: main holds the lock across waiter setup and delegates release.
            m_rel.data.with_mut(|p| unsafe { *p = 23 });
            m_rel.release();
        });
        let d = thread::spawn(move || m_drop.drop_waiter(id));
        let a = thread::spawn(move || {
            if m_acq.try_lock() {
                // SAFETY: exclusive ownership proven by `try_lock` (Acquire).
                m_acq.data.with(|p| assert_eq!(unsafe { *p }, 23));
                m_acq.release();
            }
        });
        rel.join().unwrap();
        d.join().unwrap();
        a.join().unwrap();
        assert_eq!(m.lock_state.load(Ordering::Acquire), UNLOCKED);
    });
}
