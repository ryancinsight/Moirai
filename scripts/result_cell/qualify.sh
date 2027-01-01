#!/usr/bin/env bash
# Run at the repository root on the Miri nightly. A PR checkout has the
# current base as its first parent. Supply a different revision for local use.
set -euo pipefail
base=$(git rev-parse --verify "${1:-HEAD^1}^{commit}")
echo "Comparing $base with $(git rev-parse HEAD)"
rustc -Vv
out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT
git archive "$base" moirai-utils/src | tar -x -C "$out"
flags=(--edition=2024 --cfg 'feature="std"' -Copt-level=3 -Ccodegen-units=1 -Cpanic=abort)
rustc "${flags[@]}" --crate-name baseline --crate-type rlib --out-dir "$out" "$out/moirai-utils/src/lib.rs"
rustc "${flags[@]}" --crate-name patched --crate-type rlib --out-dir "$out" moirai-utils/src/lib.rs
rustc "${flags[@]}" --extern baseline="$out/libbaseline.rlib" --extern patched="$out/libpatched.rlib" \
  -o "$out/handoff" scripts/result_cell/handoff.rs
"$out/handoff"
# Measure optimized text separately from the uninlined instantiation counts.
for lib in baseline patched; do
  rustc --edition=2024 -Copt-level=3 -Ccodegen-units=1 -Cpanic=abort --crate-type lib --emit=obj \
    --extern patched="$out/lib$lib.rlib" -o "$out/$lib.o" scripts/result_cell/mono.rs
  if command -v size >/dev/null; then size "$out/$lib.o"; fi
done
rustc --edition=2024 --cfg 'feature="std"' -Cpanic=abort -Zmir-opt-level=0 --crate-name patched --crate-type rlib --out-dir "$out" moirai-utils/src/lib.rs
rustc --edition=2024 -Cpanic=abort --crate-type lib -Zprint-mono-items=yes \
  --extern patched="$out/libpatched.rlib" --out-dir "$out" scripts/result_cell/mono.rs > "$out/mono"
grep -E 'begin_completion|take_claimed_waiter|ResultCell.*::complete' "$out/mono"
test "$(grep -c 'take_claimed_waiter::<' "$out/mono")" -eq 1
test "$(grep -c 'begin_completion::<' "$out/mono")" -eq 1
test "$(grep -c 'ResultCell.*::complete' "$out/mono")" -eq 3
