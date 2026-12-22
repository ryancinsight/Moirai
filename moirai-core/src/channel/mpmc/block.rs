//! The block policy every blocked send and recv in this channel shares.
//!
//! A blocked path sleeps the same way whichever core it sits on: `1 << round`
//! spin-loop hints per round for [`MPMC_BLOCK_SPINS`] rounds, then a condvar
//! wait guarded by that side's waiter count. Three paths block — the ring's
//! `send_bounded`/`recv_bounded` and the mutex path's `recv_unbounded` (the
//! mutex path has no capacity, so its send never waits) — so the policy lives
//! here once and they call into it. ADR-0016 item 2 asks for exactly this: one policy over both
//! cores, so a caller that never blocks compiles to the bare ring. The parking
//! half of the policy (`MpmcSignals::wait_while` and the bounded park rounds)
//! mentions no element type and compiles once in `signals.rs`; only the spin
//! loops that retry the element operation stay per element type.
//!
//! The two cores spend a round differently, which is why the budget check stays
//! with the caller rather than inside [`backoff_step`]: the ring paths retry the
//! ring while holding no lock, while the mutex paths must release the channel
//! mutex *around* the spin so the other side can make progress.

#[cfg(doc)]
use super::MPMC_BLOCK_SPINS;

/// One round of the exponential backoff: `1 << *round` spin-loop hints, then
/// advance the round.
///
/// Callers own the [`MPMC_BLOCK_SPINS`] budget check — see the [module
/// docs](self) for why.
#[inline]
pub(super) fn backoff_step(round: &mut usize) {
    for _ in 0..(1 << *round) {
        std::hint::spin_loop();
    }
    *round += 1;
}
