//! Public entry-point comparisons with an independent prefix reference.
use core::{
    cell::Cell,
    future::{Future, poll_fn},
    num::NonZeroUsize,
    pin::pin,
    task::{Context, Poll, Waker},
};
use futures::{executor::block_on, stream};
use moirai_stream::{Fold, try_fold_async};
use proptest::prelude::*;
use tracing::info_span;

fn traced(f: impl FnOnce()) {
    let subscriber = tracing_subscriber::fmt()
        .with_test_writer()
        .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
        .finish();
    tracing::subscriber::with_default(subscriber, f);
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 128, rng_seed:proptest::test_runner::RngSeed::Fixed(819),failure_persistence:None,..ProptestConfig::default() })]
    #[test]
    fn both_drivers_preserve_the_exact_prefix(items in prop::collection::vec(any::<u8>(),0..64), stop in 0_usize..66, quantum in 1_usize..12){
        traced(||{
            let budget=info_span!("arrange").in_scope(||NonZeroUsize::new(quantum).expect("positive"));
            let count=Cell::new(0);
            let source=|| items.iter().enumerate().inspect(|_|count.set(count.get()+1));
            let build=||Fold::new(Vec::new(),|out:&mut Vec<u8>,(index,value):(usize,&u8)|{
                if index==stop{return Err((index,*value));}
                out.push(*value);
                Ok(())
            });
            let (a,n,b)=info_span!("act").in_scope(||{
                let a=build().run(source());
                let n=count.replace(0);
                (a,n,block_on(build().consume(stream::iter(source()),budget)))
            });
            info_span!("assert").in_scope(||{
                let expected=items.get(stop).map_or_else(||Ok(items.clone()),|value|Err((stop,*value)));
                assert_eq!(a,expected);
                assert_eq!(b,expected);
                assert_eq!(n,(stop+1).min(items.len()));
                assert_eq!(count.get(),n);
            });
        });
    }
}

#[test]
fn suspending_transition_holds_one_item_and_cancels_by_drop() {
    traced(|| {
        let pulls = Cell::new(0);
        let dropped = Cell::new(0);
        struct Held<'a>(&'a Cell<usize>);
        impl Drop for Held<'_> {
            fn drop(&mut self) {
                self.0.set(self.0.get() + 1);
            }
        }
        let input = info_span!("arrange").in_scope(|| {
            stream::iter((0..).map(|_| {
                pulls.set(pulls.get() + 1);
                Held(&dropped)
            }))
        });
        info_span!("act").in_scope(|| {
            let mut future = pin!(try_fold_async(
                input,
                0_usize,
                NonZeroUsize::MIN,
                async |state: &mut usize, item: Held<'_>| {
                    *state += 1;
                    core::future::pending::<()>().await;
                    drop(item);
                    Ok::<_, ()>(())
                }
            ));
            let mut cx = Context::from_waker(Waker::noop());
            for _ in 0..3 {
                assert!(future.as_mut().poll(&mut cx).is_pending());
            }
            assert_eq!((pulls.get(), dropped.get()), (1, 0));
        });
        info_span!("assert").in_scope(|| assert_eq!((pulls.get(), dropped.get()), (1, 1)));
    });
}

#[test]
fn source_and_transition_pending_resume_without_replaying_items() {
    traced(|| {
        let mut events = Vec::new();
        let mut cursor = 0;
        let mut wait = true;
        let source = info_span!("arrange").in_scope(|| {
            stream::poll_fn(move |cx| {
                if wait {
                    wait = false;
                    cx.waker().wake_by_ref();
                    return Poll::Pending;
                }
                wait = true;
                cursor += 1;
                Poll::Ready((cursor <= 4).then_some(cursor))
            })
        });
        let value = info_span!("act").in_scope(|| {
            block_on(try_fold_async(
                source,
                1,
                NonZeroUsize::MIN,
                async |s: &mut i32, x: i32| {
                    let mut first = true;
                    events.push(x);
                    poll_fn(|cx| {
                        if core::mem::take(&mut first) {
                            cx.waker().wake_by_ref();
                            Poll::Pending
                        } else {
                            Poll::Ready(())
                        }
                    })
                    .await;
                    *s = *s * 10 + x;
                    Ok::<_, ()>(())
                },
            ))
        });
        info_span!("assert").in_scope(|| {
            assert_eq!(value, Ok(11234));
            assert_eq!(events, [1, 2, 3, 4]);
        });
    });
}

#[test]
fn ready_source_obeys_budget_without_lookahead() {
    traced(|| {
        let calls = Cell::new(0);
        let source = info_span!("arrange")
            .in_scope(|| stream::iter((0..).inspect(|_| calls.set(calls.get() + 1))));
        let mut work = pin!(
            Fold::new(0, |s: &mut i32, x| {
                *s += x;
                Ok::<_, ()>(())
            })
            .consume(source, NonZeroUsize::new(3).expect("positive"))
        );
        let mut cx = Context::from_waker(Waker::noop());
        for i in 1..=3 {
            let p = info_span!("act").in_scope(|| work.as_mut().poll(&mut cx));
            info_span!("assert").in_scope(|| {
                assert!(p.is_pending());
                assert_eq!(calls.get(), 3 * i);
            });
        }
    });
}
