# Release version contract

This compatibility document is embedded by the benchmark-contract test. It
contains no execution state; active work lives in [`../backlog.md`](../backlog.md)
and unowned risk in [`../gap_audit.md`](../gap_audit.md).

**Target Version**: 0.12.0 workspace, including moirai-quic and moirai-webview

- [x] [minor] Integrate current main's 0.9.2 WebView fixes; classify pending native QUIC additions and the documented pre-1.0 UDP migration under workspace 0.10.0.
- [patch] The private allocator edge accepts Mnemosyne-memory 0.10; public
  mnemosyne-memory-core 0.3 budget types and all Rust implementations remain unchanged.
- [patch] `moirai-http 0.12.1` requires `moirai-crypto 0.12.2` for its
  allocation-free WebSocket key validation and streaming SHA-1, and
  `moirai-tls 0.12.1` for the shared default verifier.
- [patch] Vectored uploads require `moirai-pal 0.12.1`, then
  `moirai-async 0.12.1`, `moirai-tls 0.12.2`, and `moirai-http 0.12.2`.
  TLS enables `futures-io-compat` in Async and retains its adapter exports.
  HTTP also requires `moirai-crypto 0.12.2`.
- [patch] `moirai-http 0.12.3` reuses response ingress storage and keeps the
  vectored transport dependency floors. Check fixed-length, chunked, and
  EOF-delimited responses at and above the configured wire-byte limit.
- [patch] The same HTTP release shares vectored writes among requests,
  responses, and WebSocket frames. Check wire lengths, partial writes,
  control frames, and HEAD response body suppression.
- [patch] Server ingress shares bounded body-window reads with the response
  decoder. Check fragmented uploads, premature EOF, prefetched byte bounds,
  and request-head delimiters split across reads.
- [patch] `moirai-http 0.12.4` preflights server response size and writes
  the head into one allocation. Verify exact wire bytes at the inclusive
  limit, one-byte-over rejection, and HEAD response body suppression.
- [patch] `moirai-http 0.12.5` moves owned origin keys and recycles one
  small idle-pool allocation. Verify LIFO order, expiry, per-origin limits,
  default and non-default Host values, and stale-connection retries.
- [patch] `moirai-http 0.12.6` keeps one validated URI per redirect hop.
  Verify relative and absolute targets, default-port equivalence, fragment
  removal, method changes, and header filtering across origins.
- [patch] The same release borrows unchanged redirect fields and reuses a
  filtered buffer. Verify repeated Connection fields, preservation of field
  order, and removal of credentials and body headers across successive hops.
- [patch] `moirai-http 0.12.7` shares initialized read windows for HTTP
  requests and responses. Verify split delimiters, exact header byte bounds,
  HTTP/1.0 and HTTP/1.1 version reporting, and prefetched payload bytes.
- [patch] `moirai-http 0.12.8` pre-sizes outgoing request heads using the
  same field lengths as server responses. Verify exact wire bytes, generated
  and explicit framing fields, and borrowed uploads across partial writes.

- [x] [patch] Fourteen real Chrome contracts, strict WASM/Windows compilation, and 1,310 native workspace tests.
- [x] [patch] Checked native method admission, registration compensation and exact callback lifetime.
- [x] [patch] Compiled Rust/WASM installed-WebView2 roundtrip, payload bounds, close/remount and profile cleanup ([actual Windows run](https://github.com/ryancinsight/Moirai/actions/runs/38539086879/job/115769121797)).

## Apple local increment

- [x] [patch] Darwin terminal leader cleanup; real descendant and status oracles.
- [x] [patch] Descriptor-free cancellation-owner rejection; WASM diagnostics.
- [x] [minor] moirai-webview 0.1.0 resource and native lifecycle implementation.
- [x] [patch] Real-file byte/MIME, traversal, symlink, socket/FIFO and inclusive-bound tests.
- [x] [patch] Apple ABI, resource, process and browser-PAL CI coverage.
- [x] [patch] Closed-peer instance messages, exact payload bounds and live-stall deadlines.
- [x] [patch] Exact capture-byte admission and production Windows PNG wiring; full computed boundary, production compilation and warning-denying checks pass.
- [ ] [patch] Continuous installed WebView2 preview acceptance on the new Windows CI job.
- [ ] [minor] Native input, lifecycle and device evidence from the active backlog.
- [ ] [minor] Provider publication and consumer standalone locks before release.
