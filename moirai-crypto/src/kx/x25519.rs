//! RFC 7748 X25519 with Fiat Crypto's generated Curve25519 field operations.

use std::hint::black_box;

use zeroize::Zeroizing;

mod field;

use field::{Field, Limb};

pub(super) const BASEPOINT: [u8; 32] = {
    let mut point = [0; 32];
    point[0] = 9;
    point
};

pub(super) fn scalar_mult(scalar: &[u8; 32], u: [u8; 32]) -> [u8; 32] {
    let (x, z) = ladder(scalar, u);
    x.mul(&invert(&z)).to_bytes()
}

pub(super) fn public_and_shared(
    scalar: &[u8; 32],
    peer: [u8; 32],
) -> ([u8; 32], Zeroizing<[u8; 32]>) {
    let (public_x, public_z) = ladder(scalar, BASEPOINT);
    let (shared_x, shared_z) = ladder(scalar, peer);
    // Invert both projective denominators together. A zero peer
    // denominator produces a zero shared result, which TLS rejects.
    let inverse = Zeroizing::new(invert(&public_z.mul(&shared_z)));
    let public = public_x.mul(&shared_z.mul(&inverse)).to_bytes();
    let shared = Zeroizing::new(shared_x.mul(&public_z.mul(&inverse)).to_bytes());
    (public, shared)
}

fn ladder(scalar: &[u8; 32], mut u: [u8; 32]) -> (Zeroizing<Field>, Zeroizing<Field>) {
    // RFC 7748 accepts both high-bit and non-canonical aliases of u.
    u[31] &= 127;
    let u = Field::from_bytes(&u);
    let u_loose = u.loose();

    // The clamped leading one initializes the ladder to (P, 2P).
    let mut x2 = Zeroizing::new(u);
    let mut z2 = Zeroizing::new(Field::ONE);
    let (x, z) = double(&u, &Field::ONE);
    let mut x3 = Zeroizing::new(x);
    let mut z3 = Zeroizing::new(z);
    let mut previous_bit = 0;

    for bit_index in (3..254).rev() {
        let bit = (scalar[bit_index / 8] >> (bit_index % 8)) & 1;
        let mask = swap_mask(previous_bit ^ bit);
        Field::conditional_swap(&mut x2, &mut x3, mask);
        Field::conditional_swap(&mut z2, &mut z3, mask);
        previous_bit = bit;

        // Differential addition and doubling keep the two ladder entries
        // one input point apart.
        let sum2 = x2.add(&z2);
        let diff2 = x2.sub(&z2);
        let diagonal = x3.sub(&z3).mul(&sum2);
        let other_diagonal = x3.add(&z3).mul(&diff2);
        *x3 = diagonal.add(&other_diagonal).square();
        *z3 = u_loose.mul(&diagonal.sub(&other_diagonal).square().loose());
        (*x2, *z2) = double_from_squares(sum2.square(), diff2.square());
    }

    let mask = swap_mask(previous_bit);
    Field::conditional_swap(&mut x2, &mut x3, mask);
    Field::conditional_swap(&mut z2, &mut z3, mask);
    // The three cleared low bits only double the selected point.
    for _ in 0..3 {
        (*x2, *z2) = double(&x2, &z2);
    }

    (x2, z2)
}

fn swap_mask(bit: u8) -> Limb {
    // Keep the optimizer from inferring a Boolean selection from the mask.
    black_box(Limb::from(bit).wrapping_neg())
}

fn double(x: &Field, z: &Field) -> (Field, Field) {
    double_from_squares(x.add(z).square(), x.sub(z).square())
}

fn double_from_squares(sum_sq: Field, diff_sq: Field) -> (Field, Field) {
    let difference = sum_sq.sub(&diff_sq);
    // With E = AA - BB, AA + 121665*E equals BB + 121666*E.
    let z = difference.mul(&diff_sq.add(&difference.mul_121666()));
    (sum_sq.mul(&diff_sq), z)
}

fn invert(z: &Field) -> Field {
    // Fixed addition chain for z^(2^255 - 21). Each ones_N is z^(2^N - 1).
    let z2 = z.square();
    let z9 = z2.square_n(2).mul(z);
    let z11 = z9.mul(&z2);
    let ones_5 = z11.square().mul(&z9);
    let ones_10 = ones_5.square_n(5).mul(&ones_5);
    let ones_20 = ones_10.square_n(10).mul(&ones_10);
    let ones_40 = ones_20.square_n(20).mul(&ones_20);
    let ones_50 = ones_40.square_n(10).mul(&ones_10);
    let ones_100 = ones_50.square_n(50).mul(&ones_50);
    let ones_200 = ones_100.square_n(100).mul(&ones_100);
    let ones_250 = ones_200.square_n(50).mul(&ones_50);
    ones_250.square_n(5).mul(&z11)
}

#[cfg(test)]
mod tests;
