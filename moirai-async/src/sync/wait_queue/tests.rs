use super::{NONE, WaitQueue, WaiterPoll};
use std::{
    sync::{Arc, Mutex},
    task::{Wake, Waker},
};

struct OrderedWake {
    id: usize,
    order: Arc<Mutex<Vec<usize>>>,
}

impl Wake for OrderedWake {
    fn wake(self: Arc<Self>) {
        self.order
            .lock()
            .expect("wake-order lock must remain available")
            .push(self.id);
    }

    fn wake_by_ref(self: &Arc<Self>) {
        self.order
            .lock()
            .expect("wake-order lock must remain available")
            .push(self.id);
    }
}

fn noop_waker() -> Waker {
    Waker::noop().clone()
}

fn ordered_waker(id: usize, order: &Arc<Mutex<Vec<usize>>>) -> Waker {
    Waker::from(Arc::new(OrderedWake {
        id,
        order: Arc::clone(order),
    }))
}

#[test]
fn cancelled_head_does_not_block_fifo_grant() {
    let mut queue = WaitQueue::new();
    let cancelled = queue.register(noop_waker());
    let active = queue.register(noop_waker());

    assert_eq!(queue.deregister(cancelled), None);
    assert!(queue.grant_oldest(17_u8).is_some());
    assert!(matches!(
        queue.poll_waiter(active, &noop_waker()),
        WaiterPoll::Granted(17)
    ));
    assert!(queue.is_empty());
}

#[test]
fn grant_all_preserves_every_pending_payload() {
    let mut queue = WaitQueue::new();
    let first = queue.register(noop_waker());
    let second = queue.register(noop_waker());

    assert_eq!(queue.grant_all(29_u8).len(), 2);
    assert!(matches!(
        queue.poll_waiter(first, &noop_waker()),
        WaiterPoll::Granted(29)
    ));
    assert!(matches!(
        queue.poll_waiter(second, &noop_waker()),
        WaiterPoll::Granted(29)
    ));
    assert!(queue.is_empty());
}

#[test]
fn grant_all_skips_cancelled_ids_and_preserves_wake_order() {
    let order = Arc::new(Mutex::new(Vec::new()));
    let mut queue = WaitQueue::new();
    let first = queue.register(ordered_waker(1, &order));
    let cancelled = queue.register(ordered_waker(2, &order));
    let third = queue.register(ordered_waker(3, &order));

    assert_eq!(queue.deregister(cancelled), None);
    for waker in queue.grant_all(31_u8) {
        waker.wake();
    }

    assert_eq!(
        *order.lock().expect("wake-order lock must remain available"),
        vec![1, 3]
    );
    assert!(matches!(
        queue.poll_waiter(first, &noop_waker()),
        WaiterPoll::Granted(31)
    ));
    assert!(matches!(
        queue.poll_waiter(cancelled, &noop_waker()),
        WaiterPoll::NotRegistered
    ));
    assert!(matches!(
        queue.poll_waiter(third, &noop_waker()),
        WaiterPoll::Granted(31)
    ));
    assert!(queue.is_empty());
}

#[test]
fn deregister_draining_last_waiter_clears_pending_queue() {
    let mut queue: WaitQueue<()> = WaitQueue::new();
    let id = queue.register(noop_waker());
    assert_eq!(queue.deregister(id), None);
    assert!(queue.is_empty());
    assert_eq!(
        (queue.pending_len, queue.pending_head, queue.pending_tail),
        (0, NONE, NONE)
    );
}

#[test]
fn consuming_last_grant_behind_cancelled_waiter_clears_pending_queue() {
    let mut queue = WaitQueue::new();
    let granted = queue.register(noop_waker());
    assert!(queue.grant_oldest(7_u8).is_some());
    let cancelled = queue.register(noop_waker());
    assert_eq!(queue.deregister(cancelled), None);
    assert!(matches!(
        queue.poll_waiter(granted, &noop_waker()),
        WaiterPoll::Granted(7)
    ));
    assert!(queue.is_empty());
    assert_eq!(
        (queue.pending_len, queue.pending_head, queue.pending_tail),
        (0, NONE, NONE)
    );
}

#[test]
fn stale_id_after_slot_reuse_is_rejected() {
    let mut queue: WaitQueue<()> = WaitQueue::new();
    let stale = queue.register(noop_waker());
    assert_eq!(queue.deregister(stale), None);
    let live = queue.register(noop_waker());
    assert_ne!(stale, live);
    assert!(matches!(
        queue.poll_waiter(stale, &noop_waker()),
        WaiterPoll::NotRegistered
    ));
    assert_eq!(queue.deregister(stale), None);
    assert!(matches!(
        queue.poll_waiter(live, &noop_waker()),
        WaiterPoll::Pending
    ));
}

#[test]
fn deregister_head_middle_tail_preserves_fifo_order() {
    let order = Arc::new(Mutex::new(Vec::new()));
    let mut queue = WaitQueue::new();
    let ids: Vec<u64> = (0..5)
        .map(|i| queue.register(ordered_waker(i, &order)))
        .collect();
    for i in [0, 2, 4] {
        assert_eq!(queue.deregister(ids[i]), None);
    }
    queue.grant_oldest(1_u8).expect("id 1").wake_by_ref();
    queue.grant_oldest(3_u8).expect("id 3").wake_by_ref();
    assert!(queue.grant_oldest(9_u8).is_none());
    assert_eq!(
        *order.lock().expect("wake-order lock must remain available"),
        vec![1, 3]
    );
}

#[test]
fn grant_moves_waker_without_cloning() {
    let wake = Arc::new(OrderedWake {
        id: 42,
        order: Arc::new(Mutex::new(Vec::new())),
    });
    let mut queue = WaitQueue::new();
    let _id = queue.register(Waker::from(Arc::clone(&wake)));
    assert_eq!(Arc::strong_count(&wake), 2);
    let granted = queue.grant_oldest(1_u8).expect("waiter must be granted");
    assert_eq!(Arc::strong_count(&wake), 2);
    drop(granted);
    assert_eq!(Arc::strong_count(&wake), 1);
}

#[test]
fn cancel_churn_reuses_slots_without_unbounded_growth() {
    let mut queue: WaitQueue<()> = WaitQueue::new();
    let live = queue.register(noop_waker());
    for _ in 0..100 {
        let transient = queue.register(noop_waker());
        assert_eq!(queue.deregister(transient), None);
    }
    assert!(queue.slots.len() <= 2 && queue.pending_len == 1);
    assert_eq!(queue.deregister(live), None);
    assert!(queue.is_empty());
}

#[test]
fn deregister_and_forward_outcomes() {
    use super::DeregisterOutcome;
    let order = Arc::new(Mutex::new(Vec::new()));
    let mut q = WaitQueue::new();
    let a = q.register(noop_waker());
    let b = q.register(ordered_waker(2, &order));
    assert!(matches!(
        q.deregister_and_forward(b),
        DeregisterOutcome::NoGrant
    ));
    let b = q.register(ordered_waker(2, &order));
    assert!(q.grant_oldest(5_u8).is_some());
    assert!(matches!(
        q.deregister_and_forward_if(a, |g| *g == 9),
        DeregisterOutcome::Unforwarded(5)
    ));
    assert!(q.grant_oldest(7_u8).is_some());
    let c = q.register(ordered_waker(3, &order));
    let DeregisterOutcome::Forwarded(w) = q.deregister_and_forward(b) else {
        panic!("grant must forward to c");
    };
    w.wake();
    assert_eq!(*order.lock().expect("order lock"), vec![3]);
    assert!(matches!(
        q.deregister_and_forward(c),
        DeregisterOutcome::Unforwarded(7)
    ));
}
