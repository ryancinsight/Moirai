# Provider boundary on 0.12

The published 0.12.1 client uses Dalek through rustls. Preserve that
boundary on the maintenance branch. The 0.12.2 protocol corrections
remain available independently of the TLS feature. The separate provider
in [#744](https://github.com/ryancinsight/Moirai/pull/744) remains subject
to the development branch's qualification plan.

Dalek 2 selects the old curve library. Dalek 3 permits 5.0, so require
5.1 directly under the provider feature. Cargo unifies these compatible
requirements. A lock alone cannot constrain a new consumer.

Use the OS randomness adapter already used by this release. Keep a
zeroizing key in one private exchange, consumed when the exchange
completes. Derive the public key once. Both rustls entry points use
the same checked completion and reject invalid key shares.
Exercise the RFC 7748 vectors, both rustls roles, handshake and signing
tests, and the normal dependency trees with and without the provider.
