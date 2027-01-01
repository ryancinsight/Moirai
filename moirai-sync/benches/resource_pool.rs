use criterion::{Criterion, criterion_group, criterion_main};
use moirai_core::bytes::byte_size;
use moirai_sync::{ShardedResourcePool, SizeBounded};
use std::hint::black_box;

struct Resource {
    size: u64,
}

impl SizeBounded for Resource {
    fn size(&self) -> u64 {
        self.size
    }
}

fn recycle_take(c: &mut Criterion) {
    let pool =
        ShardedResourcePool::with_byte_budget(1024, byte_size(1 << 20)).expect("whole bytes");
    let minimum = byte_size(64);

    c.bench_function("resource_pool/recycle_take", |b| {
        b.iter(|| {
            pool.recycle(Resource { size: 64 });
            black_box(
                pool.take_at_least_size(minimum)
                    .expect("whole bytes")
                    .expect("recycled resource must be available"),
            );
        });
    });
}

criterion_group!(benches, recycle_take);
criterion_main!(benches);
