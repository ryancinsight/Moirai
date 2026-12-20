# Loss-based throughput bound for the 1% loss case — 2026-12-19

MOI-QUIC-RECOVERY-001 concerns `delay-10ms-loss-1pct` with 16 streams × 128
echoes × 65,560 bytes, a 60 s pair deadline and 5 s operation deadlines. This
study asks whether CUBIC and NewReno can meet the deadline. They cannot, by
a factor of at least 1.2–2.6 depending on how losses are grouped (1.5–3.7× in the echo runs). The limit is their
loss response at this loss rate. Flow control, Moirai's runtime and quinn's
loss recovery are not the cause. No threshold, deadline or workload changes.

## Requirement

The workload moves 2048 × 65,560 = 134,266,880 bytes each way. In 60 s that
is 2.238 MB/s of goodput per direction, with both directions busy at once.
QUIC header, AEAD tag and STREAM framing add about 3% on 1452-byte datagrams,
so each direction needs about 2.31 MB/s on the wire. At the measured 20.9 ms
RTT, that requires a congestion window of 48 KB per direction. This is 33
datagrams at a 1452-byte MTU or 40 at 1200.

## Analytic bound (stock quinn-proto 0.11.19 controllers)

- **NewReno.** The window halves per congestion event and grows by one MTU per
  window acknowledged (byte counting). Mathis et al.:
  W̄ = sqrt(3/(2p)) = 12.2 datagrams at p = 1%.
- **CUBIC, Reno-friendly region.** quinn uses RFC 8312's time-based W_est with
  β = 0.7 and α = 3(1−β)/(1+β) = 0.529. This gives
  W̄ = sqrt(α(1+β)/(2(1−β)p)) = sqrt(1.5/p), the same 12.2 datagrams by
  design.
- **CUBIC, cubic region.** RFC 9438 gives
  W̄ = (C(3+β)/(4(1−β)))^¼ · RTT^¾ / p^¾ = 1.8 datagrams with C = 0.4. The
  Reno-friendly region therefore governs.

The model below transcribes quinn's controller code. It counts one event per
recovery period, with packet threshold 3 and time threshold 9/8. At 1%
Bernoulli loss per datagram, the window averages 14.6–14.9 datagrams.

| MTU | Model wire rate, MB/s (CUBIC / NewReno) | Window needed | Largest loss rate that meets 60 s |
|---:|---:|---:|---:|
| 1200 | 0.73 / 0.70 | 40 datagrams | 0.094% |
| 1452 | 0.88 / 0.85 | 33 datagrams | 0.14% |

MTU discovery reaches 1452 in every run (`path_mtu`). Even with both directions
perfectly overlapped, the workload needs at least 134.27 MB / (0.86 × 0.97 MB/s)
≈ 160 s at 1452. At 1200 it needs ≈ 195 s.

## Reproduction without tc/netns

The reproduction runs a userspace relay on loopback between unmodified
`quic_load` processes. Each direction gets 10 ms delay and 100 Mbit/s
serialisation. The queue limit is 1000 datagrams and the UDP payload ceiling
is 1472 bytes. Loss uses a seeded Bernoulli 1%. There is one run per row and
60 s of exchange.

| Configuration | CUBIC echoes / 2048 | NewReno echoes / 2048 |
|---|---:|---:|
| Per-datagram loss, `main` | 552 | 366 |
| Per-datagram loss, 4× stream/connection/send windows | 566 | — |
| Per-datagram loss, `send_fairness(false)` | 599 | stream exceeds the 5 s operation deadline at 6.7 s |
| Per-datagram loss, same quinn on tokio (control) | 561 | — |
| Per-datagram loss, `recv_message_into` buffer reuse | 567 | — |
| Loss per GSO unit, `main` | 1256 | 846 |
| Loss per GSO unit, `recv_message_into` buffer reuse | 1269 | — |
| CI, run 38594187033 | 1290–1383 | 815–1021 |

In single-direction bulk transfer with the same quinn and config on tokio,
the sender reaches 0.855 MB/s on the wire under per-datagram loss. That
matches the model. Under loss per GSO unit, CUBIC reaches 1.93 MB/s and
NewReno 1.95 MB/s.

### Findings

1. **The controller bound is the limit.** Congestion events roughly equal lost
   datagrams (278 events for 318 losses), and the window averages 14–16
   datagrams. No persistent-congestion collapse or PTO pathology adds to the
   textbook rate.
2. **Flow control is not the cause.** One-frame stream windows do not limit
   throughput: four-times windows make no difference. The CI also shows that
   BBR moves about 9 MB/s through the same windows. The S(B+4) memory budget
   stays as it is.
3. **Moirai's runtime is not the cause.** quinn on tokio gives the same result.
4. **Fair scheduling costs about 26–29%, but removing it fails.** The echo
   dependency costs that much against bulk (0.63 versus 0.855 MB/s, and
   1.37 versus 1.93 MB/s). Disabling `send_fairness` recovers about 8% for
   CUBIC. It also starves one stream past the 5 s operation deadline, so it is
   not adopted.
5. **CI losses come in GSO bursts.** netem decides loss once per skb, and
   quinn's UDP GSO sends up to 10 datagrams per skb. Each loss therefore drops
   a burst that triggers one congestion event. The relay averaged 5.6
   datagrams per unit in bulk transfer, which reproduces CI's 1.4 MB/s. Even
   then, single-direction bulk transfer needs at least
   134.27 MB / (1.93 × 0.97 MB/s) ≈ 72 s. The echo workload extrapolates to
   ≈ 98 s for CUBIC and ≈ 145 s for NewReno.

Two competing flows split the same bound, so the fairness case fails for the
same reason.

## Conclusion

Stock loss-based control cannot meet 60 s here. CUBIC is short by a factor of
≥ 1.2 with grouped losses and ≈ 2.6 with independent ones; NewReno by more. Meeting
the deadline would need a different controller (BBR passes), a lower loss rate
(≤ 0.14% per datagram), or a different deadline or workload. None is adopted
here.

## Outcome — 2026-12-20 ([ADR 0095](../../../../docs/adr/0095-bbr-default-loss-limited-deadlines.md))

The controller option is adopted: BBR becomes `moirai-quic`'s default and keeps
the 60 s pair deadline in every case. CUBIC and NewReno stay selectable. In
this case only, the recovery comparison holds them to the bound measured above
instead of to 60 s. Every other case keeps 60 s for every policy. Workload,
loss model, seeds, queues and the 5 s operation deadline do not change.

Each deadline comes from the archived Linux comparisons (2026-10-13 and
2026-10-14, six sources). Every loss-based flow of this case reached 60 s with
verified progress. Its completion is projected to all 2048 echoes by its
average rate and by its last-30 s rate, keeping the slower. Flows with no
verified echo (early handshake failures) carry no throughput evidence and are
excluded. Then:

deadline = ceil5(1.15 × slowest projection)

| Policy | Setting | Flows | Slowest | Mean | Deadline |
|---|---|---:|---:|---:|---:|
| CUBIC | solo (matrix) | 15 | 95.1 s | 89.3 s | 110 s |
| CUBIC | competing (fairness) | 61 | 121.3 s | 96.9 s | 140 s |
| NewReno | solo (matrix) | 15 | 148.5 s | 138.5 s | 175 s |
| NewReno | competing (fairness) | 41 | 160.7 s | 137.8 s | 185 s |

The 15% margin is about twice the slowest solo flow's excess over the solo mean
(6.5% CUBIC, 7.2% NewReno). The slowest competing CUBIC flow ran beside BBR,
which takes more than its share. The bounds agree with this study: the GSO-unit
echo extrapolations (≈ 98 s CUBIC, ≈ 145 s NewReno) fall inside them, and the
72 s bulk floor lies below them. Per-datagram loss (≈ 223 s and ≈ 336 s in the
relay) does not fall inside them. They hold only while netem drops whole GSO
units, as CI does; if that changes, re-derive them rather than raise them.

`scripts/quic_profiles.py` records the table. `derive_loss_limited_deadlines`
in `scripts/quic_recovery_audit.py` recomputes it, and `scripts/tests`
checks that the archives reproduce it exactly.
