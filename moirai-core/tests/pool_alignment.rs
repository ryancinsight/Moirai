//! A legal Rust payload can require more alignment than a provider segment.
use moirai_core::pool::LockFreeStack;

#[repr(align(2097152))]
#[derive(Debug)]
struct AtLimit;
#[repr(align(4194304))]
#[derive(Debug)]
struct AboveLimit;

#[test]
fn segments_do_not_limit_payload_alignment() {
    let _trace = tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .with_test_writer()
            .without_time()
            .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
            .finish(),
    );
    let worker = tracing::info_span!("arrange")
        .in_scope(|| std::thread::Builder::new().stack_size(128 * 1024 * 1024));
    let capacities = tracing::info_span!("act").in_scope(|| {
        worker
            .spawn(|| {
                let at = LockFreeStack::<AtLimit>::with_capacity(1);
                let above = LockFreeStack::<AboveLimit>::with_capacity(1);
                at.push(AtLimit).expect("at limit");
                above.push(AboveLimit).expect("above limit");
                (
                    at.capacity(),
                    above.capacity(),
                    at.pop().is_some(),
                    above.pop().is_some(),
                )
            })
            .expect("alignment test thread")
            .join()
            .expect("stack admits both payloads")
    });
    tracing::info_span!("assert").in_scope(|| assert_eq!(capacities, (1, 1, true, true)));
}
