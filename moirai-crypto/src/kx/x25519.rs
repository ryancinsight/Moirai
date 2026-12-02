//! RFC 7748 X25519 using fixed-width RustCrypto field operations.

use crypto_bigint::{Choice, CtAssign, U256, const_monty_params, modular::ConstMontyForm};
use zeroize::Zeroizing;

const_monty_params!(
    Curve25519Prime,
    U256,
    "7fffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffed",
    "The field modulus 2^255 - 19."
);
type Field = ConstMontyForm<Curve25519Prime, { U256::LIMBS }>;

const A24: Field = Field::new(&U256::from_u32(121665));
const INVERSE_EXPONENT: U256 =
    U256::from_be_hex("7fffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffeb");
pub(super) const BASEPOINT: [u8; 32] = {
    let mut point = [0; 32];
    point[0] = 9;
    point
};

pub(super) fn scalar_mult(scalar: &[u8; 32], mut u: [u8; 32]) -> [u8; 32] {
    let mut scalar = Zeroizing::new(*scalar);
    scalar[0] &= 248;
    scalar[31] &= 127;
    scalar[31] |= 64;

    // RFC 7748 accepts the high-bit and non-canonical aliases of u.
    u[31] &= 127;
    let u = Field::new(&U256::from_le_slice(&u));
    let mut x2 = Zeroizing::new(Field::ONE);
    let mut z2 = Zeroizing::new(Field::ZERO);
    let mut x3 = Zeroizing::new(u);
    let mut z3 = Zeroizing::new(Field::ONE);
    let mut previous_bit = Choice::FALSE;

    for bit_index in (0..255).rev() {
        let bit = Choice::from_u8_lsb((scalar[bit_index / 8] >> (bit_index % 8)) & 1);
        let swap = previous_bit ^ bit;
        conditional_swap(&mut x2, &mut x3, swap);
        conditional_swap(&mut z2, &mut z3, swap);
        previous_bit = bit;

        // Differential addition of the two ladder entries and doubling of
        // the first. The second entry stays one input point away from the first.
        let sum2 = *x2 + *z2;
        let diff2 = *x2 - *z2;
        let sum2_sq = sum2.square();
        let diff2_sq = diff2.square();
        let difference = sum2_sq - diff2_sq;
        let diagonal = (*x3 - *z3) * sum2;
        let other_diagonal = (*x3 + *z3) * diff2;
        *x3 = (diagonal + other_diagonal).square();
        *z3 = u * (diagonal - other_diagonal).square();
        *x2 = sum2_sq * diff2_sq;
        *z2 = difference * (sum2_sq + A24 * difference);
    }

    conditional_swap(&mut x2, &mut x3, previous_bit);
    conditional_swap(&mut z2, &mut z3, previous_bit);
    // Fermat inversion also maps a zero denominator to zero. The TLS layer
    // rejects an all-zero shared secret.
    (*x2 * z2.pow(&INVERSE_EXPONENT))
        .retrieve()
        .to_le_bytes()
        .into()
}

fn conditional_swap(left: &mut Field, right: &mut Field, choice: Choice) {
    let saved = Zeroizing::new(*left);
    left.ct_assign(right, choice);
    right.ct_assign(&saved, choice);
}

#[cfg(test)]
mod tests;
