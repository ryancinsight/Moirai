//! Cross-policy qualification through the public runtime.
#![cfg(feature = "iter")]
use futures::{StreamExt, executor::block_on, stream};
use moirai::{
    pipeline::SyncTask,
    stream::{Inline, Local, Scheduled, Scoped, Stage},
};
use proptest::prelude::*;
use std::{cell::Cell, num::NonZeroUsize};
use tracing::info_span;

fn check<const ORDERED: bool>(stage: Stage<ORDERED>, limit: NonZeroUsize, input: &[i16]) {
    let (expected, admitted, delivered) = info_span!("arrange", ORDERED).in_scope(|| {
        let expected = input
            .iter()
            .enumerate()
            .map(|(i, &x)| {
                let v = i64::from(x);
                (i, v * v - v - 6)
            })
            .collect::<Vec<_>>();
        (expected, Cell::new(0usize), Cell::new(0usize))
    });
    let source = || input.iter().copied().enumerate();
    let mapper = |(i, x): (usize, i16)| {
        let v = i64::from(x);
        Ok::<_, ()>((i, (v - 3) * (v + 2)))
    };
    let results = info_span!("act").in_scope(|| {
        let inline = stage
            .with(Inline)
            .try_map(source(), mapper)
            .collect::<Result<Vec<_>, _>>();
        let scoped = stage
            .with(Scoped(SyncTask))
            .try_map(source(), mapper)
            .collect::<Result<Vec<_>, _>>();
        let local = block_on(
            stage
                .with(Local)
                .try_map(stream::iter(source()), |item| async move { mapper(item) })
                .collect::<Vec<_>>(),
        );
        let measured = stream::iter(source()).inspect(|_| {
            admitted.set(admitted.get() + 1);
            assert!(admitted.get() - delivered.get() <= limit.get());
        });
        // The source can borrow local state, only the constructed futures travel.
        let scheduled = block_on(
            stage
                .with(Scheduled)
                .try_map(measured, |item| async move { mapper(item) })
                .inspect(|_| delivered.set(delivered.get() + 1))
                .collect::<Vec<_>>(),
        );
        [
            inline,
            scoped,
            local.into_iter().collect(),
            scheduled.into_iter().collect(),
        ]
    });
    info_span!("assert").in_scope(|| {
        assert_eq!(
            (admitted.get(), delivered.get()),
            (input.len(), input.len())
        );
        for values in results {
            let mut values = values.expect("successful mapping");
            if !ORDERED {
                values.sort_unstable_by_key(|&(i, _)| i);
            }
            assert_eq!(values, expected);
        }
    });
}

proptest! {
    #![proptest_config(ProptestConfig{cases:128,rng_seed:proptest::test_runner::RngSeed::Fixed(94),failure_persistence:None,..ProptestConfig::default()})]
    #[test]
    fn all_policies_preserve_each_tag_and_value(input in prop::collection::vec(any::<i16>(),0..97),width in 1_usize..=9) {
        let trace=tracing_subscriber::fmt().with_test_writer().with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL).finish();
        tracing::subscriber::with_default(trace,||{
            let limit=NonZeroUsize::new(width).expect("positive width");
            check(Stage::ordered(limit),limit,&input);
            check(Stage::completion(limit),limit,&input);
        });
    }
}
