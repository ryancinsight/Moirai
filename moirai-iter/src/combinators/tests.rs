//! Unit tests for iterator combinators.

extern crate alloc;
use super::ext::CombinatorExt;
use alloc::vec;
use alloc::vec::Vec;

#[test]
fn test_scan() {
    let numbers = vec![1, 2, 3, 4, 5];
    let sums: Vec<_> = CombinatorExt::scan(numbers.into_iter(), 0, |state, x| {
        *state += x;
        Some(*state)
    })
    .collect();
    assert_eq!(sums, vec![1, 3, 6, 10, 15]);
}

#[test]
fn test_flat_map() {
    let data = vec![vec![1, 2], vec![3, 4], vec![5]];
    let flattened: Vec<_> = CombinatorExt::flat_map(data.into_iter(), |v| v.into_iter()).collect();
    assert_eq!(flattened, vec![1, 2, 3, 4, 5]);
}

#[test]
fn test_inspect() {
    let mut inspected = Vec::new();
    let data: Vec<_> = CombinatorExt::inspect(1..=5, |x| inspected.push(*x))
        .map(|x| x * 2)
        .collect();
    assert_eq!(data, vec![2, 4, 6, 8, 10]);
    assert_eq!(inspected, vec![1, 2, 3, 4, 5]);
}

#[test]
fn test_peekable() {
    let mut iter = CombinatorExt::peekable(vec![1, 2, 3].into_iter());
    assert_eq!(iter.peek(), Some(&1));
    assert_eq!(iter.peek(), Some(&1));
    assert_eq!(iter.next(), Some(1));
    assert_eq!(iter.peek(), Some(&2));
}

#[test]
fn test_skip() {
    let data: Vec<_> = CombinatorExt::skip(1..=10, 5).collect();
    assert_eq!(data, vec![6, 7, 8, 9, 10]);
}

#[test]
fn test_skip_count_matches_std() {
    for (len, n) in [(5, 0), (5, 2), (10, 5), (3, 3), (3, 10), (0, 0), (0, 2)] {
        assert_eq!(
            CombinatorExt::skip(0..len, n).count(),
            Iterator::skip(0..len, n).count(),
            "mismatch for (0..{len}).skip({n})"
        );
    }
}

#[test]
fn test_skip_nth_overflow_advances_in_two_steps() {
    use alloc::rc::Rc;
    use core::cell::RefCell;

    struct CountingIter {
        calls: Rc<RefCell<Vec<usize>>>,
        first_result: Option<()>,
    }

    impl Iterator for CountingIter {
        type Item = ();

        fn next(&mut self) -> Option<Self::Item> {
            self.nth(0)
        }

        fn nth(&mut self, n: usize) -> Option<Self::Item> {
            let mut calls = self.calls.borrow_mut();
            let first = calls.is_empty();
            calls.push(n);
            if first { self.first_result } else { Some(()) }
        }
    }

    let calls = Rc::new(RefCell::new(Vec::new()));
    let mut iter = CombinatorExt::skip(
        CountingIter {
            calls: Rc::clone(&calls),
            first_result: Some(()),
        },
        usize::MAX,
    );
    assert_eq!(iter.nth(1), Some(()));
    assert_eq!(*calls.borrow(), vec![usize::MAX - 1, 1]);

    let calls_none = Rc::new(RefCell::new(Vec::new()));
    let mut iter_none = CombinatorExt::skip(
        CountingIter {
            calls: Rc::clone(&calls_none),
            first_result: None,
        },
        usize::MAX,
    );
    assert_eq!(iter_none.nth(1), None);
    assert_eq!(*calls_none.borrow(), vec![usize::MAX - 1]);
}

#[test]
fn test_inspect_count_and_fold_invoke_closure() {
    let mut seen_count = 0;
    let count = CombinatorExt::inspect(0..5, |_| seen_count += 1).count();
    assert_eq!((count, seen_count), (5, 5));

    let mut seen_fold = Vec::new();
    let folded =
        CombinatorExt::inspect(1..=4, |&x| seen_fold.push(x)).fold(0, |acc, x| acc * 10 + x);
    assert_eq!(folded, 1234);
    assert_eq!(seen_fold, vec![1, 2, 3, 4]);
}

#[test]
fn test_skip_while() {
    let data: Vec<_> = CombinatorExt::skip_while(1..=10, |&x| x < 5).collect();
    assert_eq!(data, vec![5, 6, 7, 8, 9, 10]);
}

#[test]
fn test_step_by() {
    let data: Vec<_> = CombinatorExt::step_by(0..10, 2).collect();
    assert_eq!(data, vec![0, 2, 4, 6, 8]);
}

#[test]
fn test_cycle() {
    let data: Vec<_> = CombinatorExt::cycle(vec![1, 2, 3].into_iter())
        .take(10)
        .collect();
    assert_eq!(data, vec![1, 2, 3, 1, 2, 3, 1, 2, 3, 1]);
}
