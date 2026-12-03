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
pub(super) const BASEPOINT: [u8; 32] = {
    let mut point = [0; 32];
    point[0] = 9;
    point
};

pub(super) fn scalar_mult(scalar: &[u8; 32], mut u: [u8; 32]) -> [u8; 32] {
    // RFC 7748 accepts the high-bit and non-canonical aliases of u.
    u[31] &= 127;
    let u = Field::new(&U256::from_le_slice(&u));

    // Clamping discards bit 255 and sets bit 254. Start with (P, 2P)
    // after that fixed leading one, without copying the private scalar.
    let mut x2 = Zeroizing::new(u);
    let mut z2 = Zeroizing::new(Field::ONE);
    let (x, z) = double(u, Field::ONE);
    let mut x3 = Zeroizing::new(x);
    let mut z3 = Zeroizing::new(z);
    let mut swap_scratch = Zeroizing::new(Field::ZERO);
    let mut previous_bit = Choice::FALSE;

    for bit_index in (3..254).rev() {
        let bit = Choice::from_u8_lsb((scalar[bit_index / 8] >> (bit_index % 8)) & 1);
        let swap = previous_bit ^ bit;
        conditional_swap(&mut x2, &mut x3, &mut swap_scratch, swap);
        conditional_swap(&mut z2, &mut z3, &mut swap_scratch, swap);
        previous_bit = bit;

        // Differential addition of the two ladder entries and doubling of
        // the first. The second entry stays one input point away from the first.
        let sum2 = *x2 + *z2;
        let diff2 = *x2 - *z2;
        let sum2_sq = sum2.square();
        let diff2_sq = diff2.square();
        let diagonal = (*x3 - *z3) * sum2;
        let other_diagonal = (*x3 + *z3) * diff2;
        *x3 = (diagonal + other_diagonal).square();
        *z3 = u * (diagonal - other_diagonal).square();
        (*x2, *z2) = double_from_squares(sum2_sq, diff2_sq);
    }

    x2.ct_assign(&x3, previous_bit);
    z2.ct_assign(&z3, previous_bit);
    // The three cleared low bits only double the selected point.
    for _ in 0..3 {
        (*x2, *z2) = double(*x2, *z2);
    }
    // Map an uninvertible denominator to zero. The TLS layer
    // rejects an all-zero shared secret.
    (*x2 * z2.invert().unwrap_or(Field::ZERO))
        .retrieve()
        .to_le_bytes()
        .into()
}

fn double(x: Field, z: Field) -> (Field, Field) {
    double_from_squares((x + z).square(), (x - z).square())
}

fn double_from_squares(sum_sq: Field, diff_sq: Field) -> (Field, Field) {
    let difference = sum_sq - diff_sq;
    (sum_sq * diff_sq, difference * (sum_sq + A24 * difference))
}

fn conditional_swap(left: &mut Field, right: &mut Field, saved: &mut Field, choice: Choice) {
    *saved = *left;
    left.ct_assign(right, choice);
    right.ct_assign(saved, choice);
}

#[cfg(test)]
mod tests;
