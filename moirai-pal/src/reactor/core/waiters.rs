//! Direction-local readiness waiters. The first entry is inline; only
//! concurrent waiters need a backing allocation.
use std::task::Waker;

#[derive(Clone, Debug)]
struct Entry {
    id: Option<u64>,
    waker: Waker,
}

/// A one-shot readiness fan-out. Raw registrations retain a single
/// replacement slot; owned registrations have independent identities.
#[derive(Clone, Debug)]
pub struct WaiterSet {
    first: Entry,
    additional: Vec<Entry>,
}

impl WaiterSet {
    pub(super) fn push(slot: &mut Option<Self>, id: Option<u64>, waker: Waker) {
        let entry = Entry { id, waker };
        if let Some(set) = slot {
            debug_assert!(id.is_some() && set.is_owned());
            set.additional.push(entry);
        } else {
            *slot = Some(Self {
                first: entry,
                additional: Vec::new(),
            });
        }
    }

    pub(in crate::reactor) fn is_owned(&self) -> bool {
        self.first.id.is_some()
    }

    /// Whether any retained task shares this wake target.
    pub fn will_wake(&self, waker: &Waker) -> bool {
        self.first.waker.will_wake(waker)
            || self.additional.iter().any(|entry| entry.waker.will_wake(waker))
    }

    /// Remove exactly one identity; return its waker for destruction unlocked.
    #[cfg(any(unix, windows))]
    pub(in crate::reactor) fn remove(slot: &mut Option<Self>, id: u64) -> Option<Waker> {
        let set = slot.as_mut()?;
        if set.first.id == Some(id) {
            if set.additional.is_empty() {
                return slot.take().map(|set| set.first.waker);
            }
            let next = set.additional.remove(0);
            return Some(std::mem::replace(&mut set.first, next).waker);
        }
        let index = set.additional.iter().position(|entry| entry.id == Some(id))?;
        Some(set.additional.remove(index).waker)
    }

    /// Refresh a live identity without reallocating or rearming the OS.
    /// Return the unused or displaced waker so callbacks run unlocked.
    #[cfg(any(unix, windows))]
    pub(in crate::reactor) fn refresh(
        slot: &mut Option<Self>,
        id: u64,
        waker: Waker,
    ) -> (bool, Waker) {
        let Some(set) = slot.as_mut() else {
            return (false, waker);
        };
        let entry = if set.first.id == Some(id) {
            Some(&mut set.first)
        } else {
            set.additional.iter_mut().find(|entry| entry.id == Some(id))
        };
        match entry {
            Some(entry) if !entry.waker.will_wake(&waker) => {
                (true, std::mem::replace(&mut entry.waker, waker))
            }
            Some(_) => (true, waker),
            None => (false, waker),
        }
    }

    /// Deliver every detached registration in insertion order. The caller
    /// must release reactor and platform locks first.
    pub(in crate::reactor) fn wake(self) {
        self.first.waker.wake();
        for entry in self.additional {
            entry.waker.wake();
        }
    }
}
