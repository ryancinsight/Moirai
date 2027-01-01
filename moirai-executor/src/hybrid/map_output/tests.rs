use super::{ChunkWriter, MapOutput, NonZeroUsize, output_chunk_range};

const fn size(value: usize) -> NonZeroUsize {
    NonZeroUsize::new(value).expect("invariant: fixture chunks are nonempty")
}
use std::string::String;
use std::sync::atomic::{AtomicUsize, Ordering};

struct Tracked<'a>(&'a AtomicUsize);

impl Drop for Tracked<'_> {
    fn drop(&mut self) {
        self.0.fetch_add(1, Ordering::Relaxed);
    }
}

#[test]
fn completed_chunks_transfer_the_original_allocation() {
    let mut output = MapOutput::new(5, size(3));
    let values = output.values_ptr();
    let completed = output.completed_ptr();

    // SAFETY: the two writers receive disjoint ranges within the five-slot
    // allocation, and both writers finish before the allocation is moved.
    unsafe {
        let mut writer = ChunkWriter::new(values, 0..3);
        writer.push(10);
        writer.push(11);
        writer.push(12);
        writer.finish(&mut *completed);
    };
    // SAFETY: this range is disjoint from the first writer and remains
    // within the same live five-slot allocation.
    unsafe {
        let mut writer = ChunkWriter::new(values, 3..5);
        writer.push(13);
        writer.push(14);
        writer.finish(&mut *completed.add(1));
    };

    let result = output.into_vec();
    assert_eq!(result.as_ptr(), values.cast::<i32>());
    assert_eq!(result, [10, 11, 12, 13, 14]);
}

#[test]
fn unfinished_writer_drops_only_its_initialized_prefix() {
    let drops = AtomicUsize::new(0);
    let mut output = MapOutput::new(4, size(4));

    // SAFETY: the writer owns the complete live four-slot allocation and
    // is dropped before the allocation itself.
    let mut writer = unsafe { ChunkWriter::new(output.values_ptr(), 0..4) };
    // SAFETY: the writer owns four uninitialized slots and receives only
    // two values before it is dropped.
    unsafe {
        writer.push(Tracked(&drops));
        writer.push(Tracked(&drops));
    }
    drop(writer);

    assert_eq!(drops.load(Ordering::Relaxed), 2);
    drop(output);
    assert_eq!(drops.load(Ordering::Relaxed), 2);
}

#[test]
fn mapper_panic_drops_current_prefix_and_completed_peers_once() {
    let drops = AtomicUsize::new(0);
    let mut output = MapOutput::new(6, size(3));
    let values = output.values_ptr();
    let completed = output.completed_ptr();

    // SAFETY: the first writer exclusively owns the first three live slots
    // and initializes the complete range before publishing it.
    unsafe {
        let mut writer = ChunkWriter::new(values, 0..3);
        writer.push(Tracked(&drops));
        writer.push(Tracked(&drops));
        writer.push(Tracked(&drops));
        writer.finish(&mut *completed);
    };

    let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        // SAFETY: the second writer exclusively owns the final three live
        // slots and is dropped while unwinding before the output owner.
        let mut writer = unsafe { ChunkWriter::new(values, 3..6) };
        // SAFETY: all three slots are initially uninitialized; only the
        // first is consumed before the simulated mapper panic.
        unsafe {
            writer.push(Tracked(&drops));
        }
        panic!("simulated mapper panic");
    }));

    // `catch_unwind` over a closure that always panics has `!` in its `Ok`
    // position, so `Err(payload)` is irrefutable and the `else` arm it used
    // to carry was unreachable.
    let payload =
        panic.expect_err("invariant: the simulated mapper panic must unwind through the writer");
    assert_eq!(
        payload.downcast_ref::<&str>().copied(),
        Some("simulated mapper panic")
    );
    assert_eq!(drops.load(Ordering::Relaxed), 1);
    drop(output);
    assert_eq!(drops.load(Ordering::Relaxed), 4);
}

#[test]
fn zero_sized_outputs_retain_their_logical_length() {
    let mut output = MapOutput::new(3, size(3));
    let values = output.values_ptr();
    let completed = output.completed_ptr();

    // SAFETY: the writer exclusively owns the full logical range of the
    // live zero-sized allocation and initializes every logical slot.
    unsafe {
        let mut writer = ChunkWriter::new(values, 0..3);
        writer.push(());
        writer.push(());
        writer.push(());
        writer.finish(&mut *completed);
    };

    assert_eq!(output.into_vec(), [(), (), ()]);
}

#[test]
fn output_chunk_range_reaches_the_usize_limit_without_overflow() {
    let chunk_size = 1_024;
    let last_chunk = usize::MAX.div_ceil(chunk_size) - 1;

    assert_eq!(output_chunk_range(usize::MAX, chunk_size, 0), 0..1_024);
    assert_eq!(
        output_chunk_range(usize::MAX, chunk_size, last_chunk),
        (usize::MAX - 1_023)..usize::MAX
    );
    assert_eq!(output_chunk_range(usize::MAX, usize::MAX, 0), 0..usize::MAX);
}

#[test]
fn borrowed_chunks_transfer_the_original_allocation_in_order() {
    let mut output = MapOutput::<u32>::new(5, size(2));
    let address = output.values.as_ptr().cast::<u32>();
    let chunks = &output.chunks();

    std::thread::scope(|scope| {
        for (index, values) in [(2, &[5][..]), (0, &[1, 2]), (1, &[3, 4])] {
            scope.spawn(move || {
                // SAFETY: each scoped job has a distinct chunk index.
                unsafe { chunks.write_chunk(index, values.iter().copied()) };
            });
        }
    });

    let values = output.into_vec();
    assert_eq!(values, [1, 2, 3, 4, 5]);
    assert_eq!(values.as_ptr(), address);
}

#[test]
fn borrowed_chunks_reject_invalid_lengths_and_duplicate_writes() {
    let drops = AtomicUsize::new(0);
    let mut output = MapOutput::new(2, size(2));
    let chunks = output.chunks();

    for (len, expected) in [(1, 1), (3, 4)] {
        let result = std::panic::catch_unwind(|| {
            // SAFETY: these sequential calls have exclusive access to index zero.
            unsafe { chunks.write_chunk(0, (0..len).map(|_| Tracked(&drops))) };
        });
        result.expect_err("invariant: the iterator yields the wrong chunk length");
        assert_eq!(drops.load(Ordering::Relaxed), expected);
    }

    // SAFETY: this write owns the only index, with no concurrent jobs.
    unsafe { chunks.write_chunk(0, [Tracked(&drops), Tracked(&drops)]) };
    let result = std::panic::catch_unwind(|| {
        // SAFETY: access is exclusive. Duplicate detection is part of the API.
        unsafe { chunks.write_chunk(0, std::iter::empty()) };
    });
    let payload = result.expect_err("invariant: the chunk is already published");
    let message = payload
        .downcast_ref::<String>()
        .expect("invariant: assert_eq formats its diagnostic");
    assert!(message.contains("invariant: the chunk is unpublished"));
    drop(output);
    assert_eq!(drops.load(Ordering::Relaxed), 6);
}

#[test]
fn disjoint_writers_leave_a_hole_and_drop_only_published_ranges() {
    use moirai_core::memory::CACHE_LINE_SIZE;
    let _trace = tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .without_time()
            .with_test_writer()
            .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
            .finish(),
    );
    for count in [CACHE_LINE_SIZE, CACHE_LINE_SIZE + 1] {
        let len = count * 2 - 1;
        let missing = count / 2;
        let drops = tracing::info_span!("arrange")
            .in_scope(|| (0..len).map(|_| AtomicUsize::new(0)).collect::<Vec<_>>());
        let mut output = MapOutput::new(len, size(2));
        let chunks = output.chunks();
        let act = tracing::info_span!("act", count).entered();
        std::thread::scope(|scope| {
            for parity in 0..2 {
                let chunks = &chunks;
                let drops = &drops;
                scope.spawn(move || {
                    for i in (parity..count).step_by(2).filter(|&i| i != missing) {
                        let range = 2 * i..(2 * i + 2).min(len);
                        // SAFETY: each parity visits each of its own indices
                        // at most once and the scope joins both before handoff.
                        unsafe {
                            chunks.write_chunk(i, drops[range].iter().map(Tracked));
                        }
                    }
                });
            }
        });
        let result = std::panic::catch_unwind(|| output.into_vec());
        drop(act);
        let _assert = tracing::info_span!("assert").entered();
        assert!(result.is_err());
        for (i, slot) in drops.iter().enumerate() {
            assert_eq!(slot.load(Ordering::Relaxed), usize::from(i / 2 != missing));
        }
    }
}
