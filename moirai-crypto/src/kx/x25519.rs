//! RFC 7748 known answers for the provider and its Dalek dependency.
use super::{ActiveKeyExchange, PublicKey, StaticSecret, X25519KeyExchange};
use x25519_dalek::{X25519_BASEPOINT_BYTES as BASEPOINT, x25519};

const ALICE: &str = "77076d0a7318a57d3c16c17251b26645df4c2f87ebc0992ab177fba51db92c2a";
const BOB: &str = "5dab087e624a8a4b79e17f8b83800ee66f3bb1292618b6fd1c2f8b27ff88e0eb";

fn bytes(hex: &str) -> [u8; 32] {
    assert_eq!(hex.len(), 64);
    std::array::from_fn(|index| u8::from_str_radix(&hex[index * 2..][..2], 16).unwrap())
}

#[test]
fn rfc_7748_key_exchange() {
    let alice = bytes(ALICE);
    let bob = bytes(BOB);
    let alice_public = x25519(alice, BASEPOINT);
    let bob_public = x25519(bob, BASEPOINT);
    assert_eq!(
        alice_public,
        bytes("8520f0098930a754748b7ddcb43ef75a0dbf3a0d26381af4eba4a98eaa9b4e6a")
    );
    assert_eq!(
        bob_public,
        bytes("de9edb7d7b7dc1b4d35b61c2ece435373f8343c85b78674dadfc7e146f882b4f")
    );
    let expected = bytes("4a5d9d5ba4ce2de1728e3bf480350f25e07e21c947d19e3376f09b3c1e161742");
    assert_eq!(x25519(alice, bob_public), expected);
    assert_eq!(x25519(bob, alice_public), expected);
    let exchange = X25519KeyExchange::new(StaticSecret::from(alice));
    assert_eq!(exchange.pub_key(), alice_public);
    let shared = exchange.finish(PublicKey::from(bob_public)).unwrap();
    assert_eq!(shared.secret_bytes(), expected);
}

#[test]
fn rfc_7748_repeated_multiplication() {
    let (mut scalar, mut u) = (BASEPOINT, BASEPOINT);
    for round in 0..1000 {
        (scalar, u) = (x25519(scalar, u), scalar);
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
    let alice = bytes(ALICE);
    for offset in 0..19 {
        let mut canonical = [0; 32];
        canonical[0] = offset;
        let expected = x25519(alice, canonical);

        let mut alias = [255; 32];
        alias[0] = 237 + offset; // p + offset
        assert_eq!(x25519(alice, alias), expected);
        alias[31] = 127;
        assert_eq!(x25519(alice, alias), expected);
    }
}

#[test]
fn ignores_the_scalar_bits_overwritten_by_clamping() {
    let scalar = bytes(ALICE);
    let peer = x25519(bytes(BOB), BASEPOINT);
    let mut alias = scalar;
    alias[0] ^= 0b0000_0111;
    alias[31] ^= 0b1100_0000;
    assert_eq!(x25519(alias, peer), x25519(scalar, peer));
}
