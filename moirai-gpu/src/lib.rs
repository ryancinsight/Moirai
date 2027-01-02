//! GPU launch-shape planning for Moirai.
//!
//! `moirai-gpu` owns the occupancy planner of atlas ADR 0002: it intersects a
//! themis [`GpuTopology`](themis::GpuTopology) with a mnemosyne
//! [`KernelResourceBudget`] into a [`LaunchShape`]. Device acquisition,
//! buffers, transfers, kernel dispatch, and synchronization belong to the
//! Hephaestus providers; Moirai does not depend on them (ADR 0041). A device
//! operation is scheduled on Moirai as an ordinary task.

#![forbid(unsafe_code)]
#![deny(missing_docs)]

pub mod occupancy;
pub mod regulator;
pub mod tile;

pub use mnemosyne_core::{KernelResourceBudget, SramCapacityBytes, TileBytes};
pub use occupancy::{
    LaunchShape, LaunchShape3D, plan_launch, plan_launch_2d, plan_launch_3d,
    plan_launch_3d_clamped, plan_persistent_launch, resident_blocks,
};
pub use regulator::{
    AdaptivePolicy, BorrowedInFlightPermit, DefaultDispatchPolicy, DeviceDescriptor,
    DispatchPolicy, HeterogeneousRegulator, InFlightPermit, PressureLevel, TelemetrySample,
    WorkSlice, WorkloadClass,
};
pub use tile::{
    TileLaunchShape, TilePlanInput, plan_sram_tile_batch, plan_tile_batch, plan_tpu_batch,
    sram_resident_tiles,
};

/// Convenient imports for Moirai GPU planning consumers.
pub mod prelude {
    pub use crate::{
        AdaptivePolicy, BorrowedInFlightPermit, DefaultDispatchPolicy, DeviceDescriptor,
        DispatchPolicy, HeterogeneousRegulator, InFlightPermit, KernelResourceBudget, LaunchShape,
        LaunchShape3D, PressureLevel, SramCapacityBytes, TelemetrySample, TileBytes,
        TileLaunchShape, TilePlanInput, WorkSlice, WorkloadClass, plan_launch, plan_launch_2d,
        plan_launch_3d, plan_launch_3d_clamped, plan_persistent_launch, plan_sram_tile_batch,
        plan_tile_batch, plan_tpu_batch, resident_blocks, sram_resident_tiles,
    };
}
