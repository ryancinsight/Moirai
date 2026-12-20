//! Private native ISA backends for the generic SIMD surface.

#[cfg(target_arch = "aarch64")]
#[expect(dead_code, reason = "arch SIMD kernels removed in R4-3d")]
mod aarch64;
#[cfg(target_arch = "x86_64")]
#[expect(dead_code, reason = "arch SIMD kernels removed in R4-3c")]
mod x86;

/// Returns true when the current x86 CPU supports AVX2.
#[inline]
pub fn has_avx2_support() -> bool {
    #[cfg(all(target_arch = "x86_64", feature = "std", not(target_arch = "wasm32")))]
    {
        std::is_x86_feature_detected!("avx2")
    }

    #[cfg(not(all(target_arch = "x86_64", feature = "std", not(target_arch = "wasm32"))))]
    {
        false
    }
}

/// Returns true when the current AArch64 CPU supports NEON.
#[inline]
pub fn has_neon_support() -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        true
    }

    #[cfg(not(target_arch = "aarch64"))]
    {
        false
    }
}
