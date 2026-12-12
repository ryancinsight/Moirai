//! A bounded many-producer, single-consumer completion queue.
use std::collections::VecDeque;

pub struct Window<T> {
    slots: VecDeque<Option<(usize, T)>>,
    head: usize,
    active: usize,
}

impl<T> Window<T> {
    pub const fn new() -> Self {
        Self {
            slots: VecDeque::new(),
            head: 0,
            active: 0,
        }
    }

    pub fn can_start<const ORDERED: bool>(&self, limit: usize, workers: usize) -> bool {
        self.active < workers && self.outstanding::<ORDERED>() < limit
    }
    pub fn outstanding<const ORDERED: bool>(&self) -> usize {
        if ORDERED {
            self.slots.len()
        } else {
            self.active + self.slots.len()
        }
    }
    pub fn reserve<const ORDERED: bool>(&mut self) {
        self.active += 1;
        if ORDERED {
            self.slots.push_back(None);
        }
    }
    pub fn publish<const ORDERED: bool>(&mut self, index: usize, value: T) {
        self.active -= 1;
        let entry = Some((index, value));
        if ORDERED {
            // Upstream retires consecutive indices. Only a completed head
            // can leave, so every outstanding index remains in this range.
            self.slots[index - self.head] = entry;
        } else {
            self.slots.push_back(entry);
        }
    }
    pub fn take(&mut self) -> Option<(usize, T)> {
        self.slots.front()?.as_ref()?;
        self.head += 1;
        self.slots.pop_front().flatten()
    }
}
