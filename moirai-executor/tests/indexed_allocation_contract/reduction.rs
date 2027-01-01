//! Ordered composition with an over-aligned Send but non-Sync accumulator.
use super::{
    HARNESS, Priority, SyncTask, ThreadScheduler,
    allocation_ledger::{MnemosyneHooks, measure},
};
use std::cell::Cell;
use tracing::info_span;

#[derive(Clone)]
#[repr(align(256))]
struct Affine(Cell<(usize, usize)>);

impl Affine {
    fn then(self, other: Self) -> Self {
        let (a, b) = self.0.get();
        let (c, d) = other.0.get();
        Self(Cell::new((
            c.wrapping_mul(a),
            c.wrapping_mul(b).wrapping_add(d),
        )))
    }
}

#[test]
fn indexed_slots_share_one_owner_even_for_wide_identities() {
    let _serial = HARNESS.lock().expect("allocation ledger");
    let _trace = tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .with_test_writer()
            .without_time()
            .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
            .finish(),
    );
    let _hooks = MnemosyneHooks::install();
    let scheduler = info_span!("arrange")
        .in_scope(|| ThreadScheduler::new(2, "reduce-owner").expect("two workers"));
    // A single worker can steal both chunks. Synchronize all three lanes
    // before measuring so neither worker can still be starting up.
    let ready = std::sync::Barrier::new(3);
    scheduler
        .for_each_indexed::<SyncTask, _>(Priority::Normal, None, 3, |_| {
            ready.wait();
        })
        .expect("all lanes ready");
    let n = 4097usize;
    let run = || {
        scheduler
            .map_reduce_indexed::<SyncTask, _, _, _>(
                Priority::Normal,
                None,
                n,
                Affine(Cell::new((1, 0))),
                |i| Affine(Cell::new((3, i + 1))),
                Affine::then,
            )
            .expect("composition")
    };
    let warm = run();
    let ((wide, small), cost) = info_span!("act").in_scope(|| {
        measure(|| {
            let wide = run();
            let small = scheduler
                .map_reduce_indexed::<SyncTask, _, _, _>(
                    Priority::Normal,
                    None,
                    n,
                    0usize,
                    |i| i + 1,
                    usize::wrapping_add,
                )
                .expect("integer sum");
            (wide, small)
        })
    });
    let _assert = info_span!("assert").entered();
    // Evaluate the original maps directly at two independent points.
    for x in [0usize, 1] {
        let expected = (0..n).fold(x, |y, i| y.wrapping_mul(3).wrapping_add(i + 1));
        for item in [&warm, &wide] {
            let (a, b) = item.0.get();
            assert_eq!(a.wrapping_mul(x).wrapping_add(b), expected);
        }
    }
    assert_eq!(small, n * (n + 1) / 2);
    assert_eq!(
        (cost.global.allocations(), cost.direct.allocations()),
        (0, 1)
    );
    assert_eq!((cost.global.retained(), cost.direct.retained()), (0, 0));
    scheduler.shutdown();
}
