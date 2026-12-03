use super::{BASEPOINT, scalar_mult};
use crypto_bigint::U256;

const ALICE: &str = "77076d0a7318a57d3c16c17251b26645df4c2f87ebc0992ab177fba51db92c2a";
const BOB: &str = "5dab087e624a8a4b79e17f8b83800ee66f3bb1292618b6fd1c2f8b27ff88e0eb";

fn bytes(hex: &str) -> [u8; 32] {
    U256::from_le_hex(hex).to_le_bytes().into()
}

#[test]
fn rfc_7748_key_exchange() {
    let alice = bytes(ALICE);
    let bob = bytes(BOB);
    let alice_public = scalar_mult(&alice, BASEPOINT);
    let bob_public = scalar_mult(&bob, BASEPOINT);
    assert_eq!(
        alice_public,
        bytes("8520f0098930a754748b7ddcb43ef75a0dbf3a0d26381af4eba4a98eaa9b4e6a")
    );
    assert_eq!(
        bob_public,
        bytes("de9edb7d7b7dc1b4d35b61c2ece435373f8343c85b78674dadfc7e146f882b4f")
    );
    let expected = bytes("4a5d9d5ba4ce2de1728e3bf480350f25e07e21c947d19e3376f09b3c1e161742");
    assert_eq!(scalar_mult(&alice, bob_public), expected);
    assert_eq!(scalar_mult(&bob, alice_public), expected);
}

#[test]
fn rfc_7748_repeated_multiplication() {
    let (mut scalar, mut u) = (BASEPOINT, BASEPOINT);
    for round in 0..1000 {
        (scalar, u) = (scalar_mult(&scalar, u), scalar);
        if round == 0 {
            assert_eq!(
                scalar,
                bytes("422c8e7a6227d7bca1350b3e2bb7279f7897b87bb6854b783c60e80311ae3079")
            );
        }
    }
    assert_eq!(
        scalar,
        bytes("684cf59ba83309552800ef566f2f4d3c1c3887c49360e3875f2eb94d99532c51")
    );
}

#[test]
fn accepts_high_bit_and_noncanonical_aliases() {
    let mut high_bit = BASEPOINT;
    high_bit[31] = 128;
    let mut noncanonical = [255; 32];
    noncanonical[0] = 246; // p + 9
    noncanonical[31] = 127;
    let alice = bytes(ALICE);
    let expected = scalar_mult(&alice, BASEPOINT);
    assert_eq!(scalar_mult(&alice, high_bit), expected);
    assert_eq!(scalar_mult(&alice, noncanonical), expected);
}

#[test]
fn ignores_the_scalar_bits_overwritten_by_clamping() {
    let scalar = bytes(ALICE);
    let peer = scalar_mult(&bytes(BOB), BASEPOINT);
    let mut alias = scalar;
    alias[0] ^= 0b0000_0111;
    alias[31] ^= 0b1100_0000;
    assert_eq!(scalar_mult(&alias, peer), scalar_mult(&scalar, peer));
}
