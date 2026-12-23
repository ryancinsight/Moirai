# Provider selection for 0.13.0

The [Métis dependency release](https://github.com/ryancinsight/Moirai/issues/976)
needs the 0.13 provider APIs and the 0.14 transport graph together. Its release
branch uses the published [0.12.2 X25519 adapter](https://github.com/ryancinsight/Moirai/pull/971)
with Dalek 3 and a minimum curve library version of 5.1. Keep both dependencies
behind the provider feature. A lock alone cannot enforce the floor for new consumers.

This preserves the reviewed rustls boundary and the 0.13 certificate, signature
and primitive changes. Both exchange roles consume a single-use secret and
reject invalid shares. Retain the known-answer tests and exercise both roles
against an independent TLS implementation in a registry-only client.

The alternative [Moirai implementation](https://github.com/ryancinsight/Moirai/pull/744)
remains on the development branch pending its own host review and performance
measurements. A future switch requires that evidence. This release makes no
performance claim for that implementation.
