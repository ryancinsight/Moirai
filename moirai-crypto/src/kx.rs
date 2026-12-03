//! Ephemeral key-exchange groups (X25519 and NIST P-256) implemented with
//! RustCrypto primitives.

use rustls::crypto::{
    ActiveKeyExchange, CompletedKeyExchange, SecureRandom, SharedSecret, SupportedKxGroup,
};
use rustls::{Error, NamedGroup};

use p256::elliptic_curve::Generate;
use p256::elliptic_curve::sec1::ToSec1Point;
use zeroize::Zeroizing;

use crate::{constant_time_eq_32, random::Getrandom};

mod x25519;

/// Ephemeral ECDH on Curve25519 (RFC 7748).
#[derive(Debug)]
pub struct X25519;

/// Ephemeral ECDH on NIST P-256 (secp256r1).
#[derive(Debug)]
pub struct P256;

impl SupportedKxGroup for X25519 {
    fn start(&self) -> Result<Box<dyn ActiveKeyExchange>, Error> {
        Ok(Box::new(X25519KeyExchange::start()?))
    }

    fn start_and_complete(&self, peer_pub_key: &[u8]) -> Result<CompletedKeyExchange, Error> {
        let peer = x25519_peer_key(peer_pub_key)?;
        let secret = new_x25519_secret()?;
        let (public, shared) = x25519::public_and_shared(&secret, peer);
        Ok(CompletedKeyExchange {
            group: self.name(),
            secret: x25519_shared_secret(&shared)?,
            pub_key: public.to_vec(),
        })
    }

    fn name(&self) -> NamedGroup {
        NamedGroup::X25519
    }
}

impl SupportedKxGroup for P256 {
    fn start(&self) -> Result<Box<dyn ActiveKeyExchange>, Error> {
        Ok(Box::new(P256KeyExchange::start()))
    }

    fn start_and_complete(&self, peer_pub_key: &[u8]) -> Result<CompletedKeyExchange, Error> {
        let peer = p256_peer_key(peer_pub_key)?;
        let exchange = P256KeyExchange::start();
        Ok(CompletedKeyExchange {
            group: self.name(),
            secret: exchange.shared_secret(&peer),
            pub_key: exchange.pub_key.as_bytes().to_vec(),
        })
    }

    fn name(&self) -> NamedGroup {
        NamedGroup::secp256r1
    }
}

struct X25519KeyExchange {
    secret: Zeroizing<[u8; 32]>,
    pub_key: [u8; 32],
}

fn x25519_peer_key(peer_pub_key: &[u8]) -> Result<[u8; 32], Error> {
    peer_pub_key
        .try_into()
        .map_err(|_| rustls::PeerMisbehaved::InvalidKeyShare.into())
}

fn new_x25519_secret() -> Result<Zeroizing<[u8; 32]>, Error> {
    let mut secret = Zeroizing::new([0; 32]);
    Getrandom.fill(&mut *secret)?;
    Ok(secret)
}

fn x25519_shared_secret(shared: &[u8; 32]) -> Result<SharedSecret, Error> {
    // Reject low-order points which yield an all-zero shared secret.
    if constant_time_eq_32(shared, &[0; 32]) {
        return Err(rustls::PeerMisbehaved::InvalidKeyShare.into());
    }
    Ok(SharedSecret::from(shared.as_slice()))
}

impl X25519KeyExchange {
    fn start() -> Result<Self, Error> {
        let secret = new_x25519_secret()?;
        let pub_key = x25519::scalar_mult(&secret, x25519::BASEPOINT);
        Ok(Self { secret, pub_key })
    }
}

impl ActiveKeyExchange for X25519KeyExchange {
    fn complete(self: Box<Self>, peer_pub_key: &[u8]) -> Result<SharedSecret, Error> {
        let peer = x25519_peer_key(peer_pub_key)?;
        let shared = Zeroizing::new(x25519::scalar_mult(&self.secret, peer));
        x25519_shared_secret(&shared)
    }

    fn pub_key(&self) -> &[u8] {
        &self.pub_key
    }

    fn group(&self) -> NamedGroup {
        NamedGroup::X25519
    }
}

struct P256KeyExchange {
    secret: p256::ecdh::EphemeralSecret,
    pub_key: p256::Sec1Point,
}

fn p256_peer_key(peer_pub_key: &[u8]) -> Result<p256::PublicKey, Error> {
    p256::PublicKey::from_sec1_bytes(peer_pub_key)
        .map_err(|_| rustls::PeerMisbehaved::InvalidKeyShare.into())
}

impl P256KeyExchange {
    fn start() -> Self {
        let secret = p256::ecdh::EphemeralSecret::generate();
        let pub_key = secret.public_key().to_sec1_point(false);
        Self { secret, pub_key }
    }

    fn shared_secret(&self, peer: &p256::PublicKey) -> SharedSecret {
        let shared = self.secret.diffie_hellman(peer);
        SharedSecret::from(shared.raw_secret_bytes().as_slice())
    }
}

impl ActiveKeyExchange for P256KeyExchange {
    fn complete(self: Box<Self>, peer_pub_key: &[u8]) -> Result<SharedSecret, Error> {
        Ok(self.shared_secret(&p256_peer_key(peer_pub_key)?))
    }

    fn pub_key(&self) -> &[u8] {
        self.pub_key.as_bytes()
    }

    fn group(&self) -> NamedGroup {
        NamedGroup::secp256r1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn p256_exchanges_uncompressed_sec1_points() {
        let alice = P256.start().unwrap();
        let bob = P256.start().unwrap();
        let alice_public: [u8; 65] = alice.pub_key().try_into().unwrap();
        let bob_public: [u8; 65] = bob.pub_key().try_into().unwrap();
        assert_eq!(alice_public[0], 0x04);
        assert_eq!(bob_public[0], 0x04);
        let alice_shared = alice.complete(&bob_public).unwrap();
        let bob_shared = bob.complete(&alice_public).unwrap();
        assert_eq!(alice_shared.secret_bytes(), bob_shared.secret_bytes());

        let client = P256.start().unwrap();
        let server = P256.start_and_complete(client.pub_key()).unwrap();
        assert_eq!(server.group, NamedGroup::secp256r1);
        assert_eq!(server.pub_key.len(), 65);
        let client_secret = client.complete(&server.pub_key).unwrap();
        assert_eq!(client_secret.secret_bytes(), server.secret.secret_bytes());
    }

    #[test]
    fn x25519_rejects_wrong_lengths_and_noncontributory_points() {
        let mut one = [0; 32];
        one[0] = 1;
        let mut noncanonical_zero = [255; 32];
        noncanonical_zero[0] = 237;
        noncanonical_zero[31] = 127;
        for peer in [&[0; 31][..], &[0; 33], &[0; 32], &one, &noncanonical_zero] {
            let exchange = X25519.start().expect("OS randomness must be available");
            assert_eq!(exchange.pub_key().len(), 32);
            assert!(matches!(
                exchange.complete(peer),
                Err(Error::PeerMisbehaved(
                    rustls::PeerMisbehaved::InvalidKeyShare
                ))
            ));
            assert!(matches!(
                X25519.start_and_complete(peer),
                Err(Error::PeerMisbehaved(
                    rustls::PeerMisbehaved::InvalidKeyShare
                ))
            ));
        }
    }
}
