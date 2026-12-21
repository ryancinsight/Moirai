//! Round-robin readiness for slots, shared by ordered and unordered buffers.

use core::sync::atomic::{AtomicUsize, Ordering};

const WORD_BITS: usize = usize::BITS as usize;

pub(super) struct ReadyBits {
    first: AtomicUsize,
    overflow: Box<[AtomicUsize]>,
    slots: usize,
}

impl ReadyBits {
    pub(super) fn new(slots: usize) -> Self {
        assert!(slots > 0, "a wake block needs at least one slot");
        let overflow = slots.div_ceil(WORD_BITS) - 1;
        Self {
            first: AtomicUsize::new(0),
            overflow: core::iter::repeat_with(|| AtomicUsize::new(0))
                .take(overflow)
                .collect(),
            slots,
        }
    }

    fn word(&self, index: usize) -> &AtomicUsize {
        match index {
            0 => &self.first,
            index => &self.overflow[index - 1],
        }
    }

    pub(super) fn set(&self, index: usize) {
        assert!(index < self.slots, "wake index must name a retained slot");
        let word = self.word(index / WORD_BITS);
        let bit = 1usize << (index % WORD_BITS);
        // Publish the wake before the parent observes the bit.
        word.fetch_or(bit, Ordering::Release);
    }

    pub(super) fn take_one(&self, cursor: &mut usize) -> Option<usize> {
        let start = *cursor;
        debug_assert!(start < self.slots);
        let index = if self.overflow.is_empty() {
            let mask = usize::MAX << start;
            // A single snapshot covers both sides of the cursor. Only indices
            // naming real slots can be set, including in a partial last word.
            claim(&self.first, |bits| {
                let forward = bits & mask;
                if forward == 0 { bits } else { forward }
            })
        } else {
            self.take_wrapping(start)
        }?;
        let next = index + 1;
        *cursor = if next == self.slots { 0 } else { next };
        Some(index)
    }

    /// Claim the first ready bit at or after `start`, wrapping to the front.
    ///
    /// Bits past the last slot are never set, so no word needs a tail mask.
    /// The wrap pass rescans the cursor's own word whole: its bits from
    /// `start` up were just seen clear, so it still yields the lowest bit
    /// below `start` first, and a bit set since then is a valid claim too.
    fn take_wrapping(&self, start: usize) -> Option<usize> {
        let words = self.overflow.len() + 1;
        let first = start / WORD_BITS;
        let mut mask = usize::MAX << (start % WORD_BITS);
        let mut word = first;
        while word < words {
            if let Some(bit) = claim(self.word(word), |bits| bits & mask) {
                return Some(word * WORD_BITS + bit);
            }
            mask = usize::MAX;
            word += 1;
        }
        for word in 0..first + 1 {
            if let Some(bit) = claim(self.word(word), |bits| bits) {
                return Some(word * WORD_BITS + bit);
            }
        }
        None
    }
}

fn claim(word: &AtomicUsize, select: impl Fn(usize) -> usize) -> Option<usize> {
    let mut observed = word.load(Ordering::Acquire);
    loop {
        let selected = select(observed);
        if selected == 0 {
            return None;
        }
        let index = selected.trailing_zeros() as usize;
        let bit = 1usize << index;
        match word.compare_exchange_weak(
            observed,
            observed & !bit,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            Ok(_) => return Some(index),
            Err(current) => observed = current,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{ReadyBits, WORD_BITS};

    #[test]
    fn single_word_wraps_and_visits_each_bit_once() {
        let bits = ReadyBits::new(WORD_BITS);
        let mut cursor = WORD_BITS - 2;
        for index in [0, 1, WORD_BITS - 1] {
            bits.set(index);
        }
        for expected in [WORD_BITS - 1, 0, 1] {
            assert_eq!(bits.take_one(&mut cursor), Some(expected));
        }
        assert_eq!(bits.take_one(&mut cursor), None);
        assert!(bits.overflow.is_empty());
    }

    #[test]
    fn overflow_and_partial_tail_preserve_round_robin_order() {
        let bits = ReadyBits::new(2 * WORD_BITS + 3);
        let mut cursor = WORD_BITS - 1;
        for index in [0, WORD_BITS - 1, WORD_BITS + 2, 2 * WORD_BITS + 2] {
            bits.set(index);
            bits.set(index);
        }
        for expected in [WORD_BITS - 1, WORD_BITS + 2, 2 * WORD_BITS + 2, 0] {
            assert_eq!(bits.take_one(&mut cursor), Some(expected));
        }
        assert_eq!(bits.take_one(&mut cursor), None);
    }
}
