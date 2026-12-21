//! Direction-local readiness waiters. Single registrations are inline;
//! only concurrent waiters need a backing allocation.
use std::task::Waker;

#[derive(Clone, Debug)]
struct Entry {
    // Zero is reserved for the raw (replacement) registration API.
    id: u64,
    waker: Waker,
}

#[derive(Clone, Debug)]
enum Storage {
    One(Entry),
    Many(Vec<Entry>),
}

/// One-shot readiness fan-out. Raw registrations retain a single
/// replacement slot; owned registrations have independent identities.
#[derive(Clone, Debug)]
pub(crate) struct WaiterSet {
    storage: Storage,
}

impl WaiterSet {
    pub(super) fn push(slot: &mut Option<Self>, id: Option<u64>, waker: Waker) {
        let entry = Entry {
            id: id.unwrap_or(0),
            waker,
        };
        match slot {
            Some(set) => {
                debug_assert!(entry.id != 0 && set.is_owned());
                match &mut set.storage {
                    Storage::Many(entries) => entries.push(entry),
                    Storage::One(_) => {
                        let old = slot.take().expect("inline waiter");
                        let Storage::One(first) = old.storage else {
                            unreachable!("inline waiter became shared");
                        };
                        *slot = Some(Self {
                            storage: Storage::Many(vec![first, entry]),
                        });
                    }
                }
            }
            None => {
                *slot = Some(Self {
                    storage: Storage::One(entry),
                })
            }
        }
    }

    pub(in crate::reactor) fn is_owned(&self) -> bool {
        match &self.storage {
            Storage::One(entry) => entry.id != 0,
            Storage::Many(_) => true,
        }
    }

    /// Whether any retained task shares this wake target.
    #[cfg(all(test, windows))]
    pub(crate) fn will_wake(&self, waker: &Waker) -> bool {
        match &self.storage {
            Storage::One(entry) => entry.waker.will_wake(waker),
            Storage::Many(entries) => entries.iter().any(|entry| entry.waker.will_wake(waker)),
        }
    }

    /// Remove exactly one identity; return its waker for destruction unlocked.
    #[cfg(any(unix, windows))]
    pub(in crate::reactor) fn remove(slot: &mut Option<Self>, id: u64) -> Option<Waker> {
        let set = slot.as_mut()?;
        match &mut set.storage {
            Storage::One(entry) => {
                if entry.id != id {
                    return None;
                }
                let removed = slot.take().expect("inline waiter");
                let Storage::One(entry) = removed.storage else {
                    unreachable!("inline waiter became shared");
                };
                Some(entry.waker)
            }
            Storage::Many(entries) => {
                let index = entries.iter().position(|entry| entry.id == id)?;
                let removed = entries.remove(index);
                if entries.len() == 1 {
                    let remaining = entries.pop().expect("last retained waiter");
                    set.storage = Storage::One(remaining);
                }
                Some(removed.waker)
            }
        }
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
        let entry = match &mut set.storage {
            Storage::One(entry) if entry.id == id => Some(entry),
            Storage::One(_) => None,
            Storage::Many(entries) => entries.iter_mut().find(|entry| entry.id == id),
        };
        match entry {
            Some(entry) if !entry.waker.will_wake(&waker) => {
                (true, std::mem::replace(&mut entry.waker, waker))
            }
            Some(_) => (true, waker),
            None => (false, waker),
        }
    }

    /// Deliver all detached registrations in insertion order. The caller
    /// must release reactor and platform locks first.
    pub(in crate::reactor) fn wake(self) {
        match self.storage {
            Storage::One(entry) => entry.waker.wake(),
            Storage::Many(entries) => {
                for entry in entries {
                    entry.waker.wake();
                }
            }
        }
    }
}

#[cfg(all(test, any(unix, windows)))]
mod tests {
    use super::*;

    #[test]
    fn shared_waiters_allocate_only_for_multiple_entries() {
        let mut slot = None;
        WaiterSet::push(&mut slot, Some(1), Waker::noop().clone());
        assert!(matches!(
            slot.as_ref().expect("single").storage,
            Storage::One(_)
        ));
        WaiterSet::push(&mut slot, Some(2), Waker::noop().clone());
        assert!(matches!(
            slot.as_ref().expect("shared").storage,
            Storage::Many(_)
        ));
        assert!(WaiterSet::remove(&mut slot, 2).is_some());
        assert!(matches!(
            slot.as_ref().expect("single again").storage,
            Storage::One(_)
        ));
        assert!(WaiterSet::remove(&mut slot, 2).is_none());
        assert!(WaiterSet::remove(&mut slot, 1).is_some());
        assert!(slot.is_none());
    }
}
