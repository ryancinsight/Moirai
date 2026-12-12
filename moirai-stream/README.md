# moirai-stream

Fold a sequence with one owned state and a concrete, fallible transition.
Use Fold::run with an iterator, Fold::consume with a futures-core Stream,
or try_fold_async for a transition that borrows state across an await.
The drivers use no_std and require no allocator or executor dependency.
A nonzero budget bounds successful steps before a cooperative yield.
The first error stops consumption. Dropping a future releases owned work.
External effects already performed by a step persist.

See the [design](https://github.com/ryancinsight/Moirai/blob/main/docs/stream-fold.md)
for ordering and bounded composition with moirai-iter.
