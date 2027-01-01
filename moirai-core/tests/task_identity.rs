//! Exercise the public identity contract with and without result storage.
use moirai_core::{TaskHandle, TaskId};

#[test]
fn detached_handle_preserves_every_id_bit() {
    let _trace = tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .with_test_writer()
            .without_time()
            .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
            .finish(),
    );
    let ids = tracing::info_span!("arrange")
        .in_scope(|| [0, 1, 1 << 32, 1 << 63, u64::MAX].map(TaskId::new));
    for id in ids {
        let detached =
            tracing::info_span!("act", ?id).in_scope(|| TaskHandle::<[u8; 128]>::new_detached(id));
        tracing::info_span!("assert", ?id).in_scope(|| {
            assert_eq!(detached.id(), id);
            #[cfg(not(feature = "std"))]
            {
                assert_eq!(TaskHandle::<()>::new(id).id(), id);
                assert_eq!(size_of_val(&detached), size_of::<TaskId>());
            }
        });
    }
}
