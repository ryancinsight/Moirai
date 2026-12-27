# ADR 0095: BBR default and loss-limited pair deadlines

Date: 2026-12-20
Status: Accepted

Change class: [minor]. Target: unreleased moirai-quic (next minor).
Supersedes the acceptance clause of [ADR 0079](0079-congestion-policy-measurements.md)
("no default changes merely because an alternative is faster; no larger
deadline ... establishes acceptance"): the default changes everywhere, and
the deadline changes only for the one case below. Everything
else in ADR 0079 stands.

## Context

MOI-QUIC-RECOVERY-001 is the `delay-10ms-loss-1pct` case with 16 streams x
128 echoes x 65,560 bytes, a 60 s pair deadline and 5 s operation deadlines.
The [December 19 study](../../moirai-quic/measurements/recovery/2026-12-19/README.md)
shows that CUBIC and NewReno cannot meet 60 s there. At 1% random loss their
windows settle near 12-15 datagrams. That carries about 0.85 MB/s per
direction at MTU 1452, against the 2.238 MB/s that 60 s needs. Flow control,
Moirai's runtime and quinn's loss recovery are not the cause. Quinn's BBR
completes the same case solo in 13.2-15.7 s in all 15 archived runs, in at
most 17.2 s beside CUBIC and in at most 27.1 s beside a second BBR flow. Its
two archived competing failures stopped at 4 s with no verified echo, in the
separate handshake-recovery problem, not on throughput.

## Decision

1. `CongestionPolicy::Bbr` replaces `ExperimentalBbr` and is the default.
   CUBIC and NewReno stay selectable. Quinn still labels its BBR experimental.
   BBR does not read random loss as congestion, so it keeps its rate under
   loss. The same property lets it take more than its share against loss-based
   flows and grow standing queues; ADR 0079's competing-flow evidence records
   sampled Jain indices of 0.557-0.582 beside CUBIC. Moirai accepts that
   tradeoff because BBR is the only stock controller that meets the deadline
   under random loss.
2. The default policy keeps the 60 s pair deadline in every case, solo and
   competing. The original-gate tolerance of the 1% loss timeouts is removed:
   every failure blocks.
3. CUBIC and NewReno keep 60 s in every case except the loss-limited one. There
   they are held to their measured limit, never beyond it:

   | policy | setting | flows | slowest | mean | deadline |
   |---|---|---:|---:|---:|---:|
   | CUBIC | solo | 15 | 95.1 s | 89.3 s | 110 s |
   | CUBIC | competing | 61 | 121.3 s | 96.9 s | 140 s |
   | NewReno | solo | 15 | 148.5 s | 138.5 s | 175 s |
   | NewReno | competing | 41 | 160.7 s | 137.8 s | 185 s |

## Derivation

Every loss-based flow of this case in the archived Linux comparisons
(2026-10-13 and 2026-10-14, six sources) reached its 60 s deadline with
verified progress. Each flow's completion is projected to all 2048 echoes
twice: by its average rate over the whole exchange and by its rate over its
last 30 s. The slower projection is kept. Flows with no verified echo (early
handshake failures under the 5 s operation deadline) carry no throughput
evidence and are excluded; they remain failures in their own studies.

deadline = ceil5(1.15 x slowest projection)

The 15% margin is about twice the slowest solo flow's excess over the solo
mean (6.5% CUBIC, 7.2% NewReno). A competing pair shares the kernel queues
with a second flow, which slows the loss-based flow further. Its slowest
projection is CUBIC beside BBR, so the competing setting has its own bound.

The bound agrees with the model. Under CI's netem, loss falls once per GSO
unit, and bulk transfer needs at least 72 s. The fair-scheduling cost of the
echo workload (26-29%) puts CUBIC near 98 s and NewReno near 145 s in the
relay reproduction. Both fall inside the table. Per-datagram loss (about
223 s / 336 s in the relay) does not. A change in loss granularity, such as
disabling UDP GSO, therefore needs a new derivation, not a larger deadline.

`scripts/quic_profiles.py` holds the table. `scripts/quic_recovery_audit.py`
(`derive_loss_limited_deadlines`) re-derives it, and `scripts/tests` asserts
that the archived evidence reproduces it exactly.

## Enforcement

The recovery driver passes each flow's deadline to both `quic_load` probes,
which enforce the same whole-pair deadline. Reports record the table
(`pair_deadlines`) and each flow's `pair_deadline_seconds`. The audit
rejects any other value and any successful exchange at or past its deadline.
Archived shards keep their labels (`bbr-experimental`) and their uniform
60 s, and audit exactly as before.

## Consequences

Established sessions of all three policies can now meet their deadlines. The
competing (fairness) runs still also depend on the open handshake-recovery
problem: archived runs lost 11 CUBIC, 13 NewReno and 2 BBR competing flows
before any echo, and those still fail. A CUBIC or NewReno
regression past its bound still fails. Selecting CUBIC or NewReno does not
change any transport contract; only the measurement deadline differs for this
one case. Workloads, payloads, seeds, queues and operation deadlines stay the
same. The handshake-recovery work in MOI-QUIC-RECOVERY-001 stays open and
separate.
