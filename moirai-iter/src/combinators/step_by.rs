//! StepBy iterator adapter.

/// Iterator adapter that yields every nth element.
#[derive(Clone)]
pub struct StepBy<I> {
    iter: I,
    step: usize,
    first_take: bool,
}

impl<I> StepBy<I> {
    /// Creates a new `StepBy` adapter.
    #[inline]
    pub fn new(iter: I, step: usize) -> Self {
        assert!(step != 0);
        StepBy {
            iter,
            step: step - 1,
            first_take: true,
        }
    }
}

impl<I> Iterator for StepBy<I>
where
    I: Iterator,
{
    type Item = I::Item;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.first_take {
            self.first_take = false;
            self.iter.next()
        } else {
            self.iter.nth(self.step)
        }
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let (low, high) = self.iter.size_hint();
        let step = self.step + 1;
        let low = if self.first_take {
            low.div_ceil(step)
        } else {
            low / step
        };
        let high = high.map(|h| {
            if self.first_take {
                h.div_ceil(step)
            } else {
                h / step
            }
        });
        (low, high)
    }

    #[inline]
    fn nth(&mut self, mut n: usize) -> Option<Self::Item> {
        if self.first_take {
            self.first_take = false;
            let first = self.iter.next()?;
            if n == 0 {
                return Some(first);
            }
            n -= 1;
        }
        let step = self.step + 1;
        if let Some(offset) = n.checked_mul(step).and_then(|x| x.checked_add(self.step)) {
            self.iter.nth(offset)
        } else {
            self.iter.nth(self.step).and_then(|_| {
                for _ in 0..n - 1 {
                    self.iter.nth(self.step)?;
                }
                self.iter.nth(self.step)
            })
        }
    }
}

impl<I> ExactSizeIterator for StepBy<I>
where
    I: ExactSizeIterator,
{
    #[inline]
    fn len(&self) -> usize {
        let len = self.iter.len();
        let step = self.step + 1;
        if self.first_take {
            len.div_ceil(step)
        } else {
            len / step
        }
    }
}

#[cfg(test)]
mod tests {
    use super::StepBy;

    #[test]
    fn nth_handles_addition_overflow_without_saturating() {
        let mut it = StepBy::new(0_u128.., usize::MAX);
        assert_eq!(it.next(), Some(0));
        // step = usize::MAX, n = 1 => n * step + (step - 1) overflows usize.
        assert_eq!(it.nth(1), Some(2 * usize::MAX as u128));
    }

    #[test]
    fn nth_short_circuits_none_on_non_fused_iter() {
        struct OnceNoneThenSome(u8);
        impl Iterator for OnceNoneThenSome {
            type Item = u8;
            fn next(&mut self) -> Option<u8> {
                let s = self.0;
                self.0 += 1;
                (s > 0).then_some(s)
            }
        }
        let mut it = StepBy::new(OnceNoneThenSome(0), 1);
        assert_eq!(it.nth(1), None);
    }
}
