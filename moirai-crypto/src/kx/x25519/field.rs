//! Curve25519 field operations with Fiat Crypto's generated limb bounds.

#[cfg(not(target_pointer_width = "64"))]
use fiat_crypto::curve25519_32 as fiat;
#[cfg(target_pointer_width = "64")]
use fiat_crypto::curve25519_64 as fiat;

use fiat::{
    fiat_25519_add, fiat_25519_carry_mul, fiat_25519_carry_scmul_121666, fiat_25519_carry_square,
    fiat_25519_from_bytes, fiat_25519_loose_field_element as LooseLimbs, fiat_25519_relax,
    fiat_25519_sub, fiat_25519_tight_field_element as TightLimbs, fiat_25519_to_bytes,
};
use zeroize::Zeroize;

#[cfg(target_pointer_width = "64")]
pub(super) type Limb = u64;
#[cfg(not(target_pointer_width = "64"))]
pub(super) type Limb = u32;

// Addition and subtraction produce loose bounds accepted directly by the
// generated multiply and square routines. Keep the two types distinct.
#[derive(Clone, Copy)]
pub(super) struct Field {
    limbs: TightLimbs,
}

pub(super) struct Loose(LooseLimbs);

impl Field {
    const ZERO: Self = Self {
        limbs: TightLimbs([0; _]),
    };
    pub(super) const ONE: Self = {
        let mut one = Self::ZERO;
        one.limbs.0[0] = 1;
        one
    };

    pub(super) fn from_bytes(bytes: &[u8; 32]) -> Self {
        let mut result = Self::ZERO;
        fiat_25519_from_bytes(&mut result.limbs, bytes);
        result
    }

    pub(super) fn to_bytes(self) -> [u8; 32] {
        let mut bytes = [0; 32];
        fiat_25519_to_bytes(&mut bytes, &self.limbs);
        bytes
    }

    pub(super) fn add(&self, other: &Self) -> Loose {
        let mut result = LooseLimbs([0; _]);
        fiat_25519_add(&mut result, &self.limbs, &other.limbs);
        Loose(result)
    }

    pub(super) fn sub(&self, other: &Self) -> Loose {
        let mut result = LooseLimbs([0; _]);
        fiat_25519_sub(&mut result, &self.limbs, &other.limbs);
        Loose(result)
    }

    pub(super) fn loose(&self) -> Loose {
        let mut result = LooseLimbs([0; _]);
        fiat_25519_relax(&mut result, &self.limbs);
        Loose(result)
    }

    pub(super) fn mul(&self, other: &Self) -> Self {
        self.loose().mul(&other.loose())
    }

    pub(super) fn square(&self) -> Self {
        self.loose().square()
    }

    pub(super) fn square_n(mut self, count: usize) -> Self {
        for _ in 0..count {
            self = self.square();
        }
        self
    }

    pub(super) fn conditional_swap(left: &mut Self, right: &mut Self, mask: Limb) {
        for (left, right) in left.limbs.0.iter_mut().zip(&mut right.limbs.0) {
            let difference = (*left ^ *right) & mask;
            *left ^= difference;
            *right ^= difference;
        }
    }
}

impl Zeroize for Field {
    fn zeroize(&mut self) {
        self.limbs.0.zeroize();
    }
}

impl Loose {
    pub(super) fn mul(&self, other: &Self) -> Field {
        let mut result = Field::ZERO;
        fiat_25519_carry_mul(&mut result.limbs, &self.0, &other.0);
        result
    }

    pub(super) fn square(&self) -> Field {
        let mut result = Field::ZERO;
        fiat_25519_carry_square(&mut result.limbs, &self.0);
        result
    }

    pub(super) fn mul_121666(&self) -> Field {
        let mut result = Field::ZERO;
        fiat_25519_carry_scmul_121666(&mut result.limbs, &self.0);
        result
    }
}
