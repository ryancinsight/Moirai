//! Software private-key signing (ECDSA P-256/P-384 and RSA) used by the
//! [`crate::provider`]'s [`rustls::crypto::KeyProvider`].
//!
//! This enables the provider to be used for TLS server authentication and TLS
//! client-certificate authentication, in addition to certificate verification.

use std::sync::Arc;

use rustls::pki_types::{PrivateKeyDer, SubjectPublicKeyInfoDer};
use rustls::sign::{Signer, SigningKey};
use rustls::{Error, SignatureAlgorithm, SignatureScheme};

use p256::pkcs8::DecodePrivateKey as _;
use p256::pkcs8::EncodePublicKey as _;
use rsa::pkcs1::DecodeRsaPrivateKey as _;
use rsa::signature::Signer as _;

/// Parse any supported private key (ECDSA P-256/P-384 or RSA) from DER.
pub fn any_supported_type(der: &PrivateKeyDer<'static>) -> Result<Arc<dyn SigningKey>, Error> {
    if let Ok(key) = EcdsaP256SigningKey::from_der(der) {
        return Ok(Arc::new(key));
    }
    if let Ok(key) = EcdsaP384SigningKey::from_der(der) {
        return Ok(Arc::new(key));
    }
    if let Ok(key) = RsaSigningKey::from_der(der) {
        return Ok(Arc::new(key));
    }
    Err(Error::General(
        "moirai-crypto: unsupported or malformed private key".into(),
    ))
}

/// A key's DER `SubjectPublicKeyInfo`, encoded once when the key is parsed.
///
/// rustls reads it through [`SigningKey::public_key`] to check that a
/// certificate matches its private key (`CertifiedKey::keys_match`) and for
/// raw-public-key authentication (RFC 7250).
#[derive(Debug)]
struct PublicKeySpki(Box<[u8]>);

impl PublicKeySpki {
    fn encode<E>(der: Result<p256::pkcs8::Document, E>) -> Result<Self, ()> {
        der.map(|document| Self(document.as_bytes().into()))
            .map_err(|_| ())
    }

    fn der(&self) -> SubjectPublicKeyInfoDer<'_> {
        SubjectPublicKeyInfoDer::from(&*self.0)
    }
}

// -------------------------------------------------------------------------
// ECDSA
// -------------------------------------------------------------------------

#[derive(Debug)]
struct EcdsaP256SigningKey(Arc<p256::ecdsa::SigningKey>, PublicKeySpki);

impl EcdsaP256SigningKey {
    fn from_der(der: &PrivateKeyDer<'static>) -> Result<Self, ()> {
        let key = match der {
            PrivateKeyDer::Pkcs8(k) => {
                p256::ecdsa::SigningKey::from_pkcs8_der(k.secret_pkcs8_der()).map_err(|_| ())?
            }
            // A SEC1 key is an ASN.1 `ECPrivateKey`, not a raw scalar.
            PrivateKeyDer::Sec1(k) => p256::ecdsa::SigningKey::from(
                p256::SecretKey::from_sec1_der(k.secret_sec1_der()).map_err(|_| ())?,
            ),
            _ => return Err(()),
        };
        let spki = PublicKeySpki::encode(key.verifying_key().to_public_key_der())?;
        Ok(Self(Arc::new(key), spki))
    }
}

impl SigningKey for EcdsaP256SigningKey {
    fn choose_scheme(&self, offered: &[SignatureScheme]) -> Option<Box<dyn Signer>> {
        offered
            .contains(&SignatureScheme::ECDSA_NISTP256_SHA256)
            .then(|| Box::new(EcdsaP256Signer(self.0.clone())) as Box<dyn Signer>)
    }

    fn algorithm(&self) -> SignatureAlgorithm {
        SignatureAlgorithm::ECDSA
    }

    fn public_key(&self) -> Option<SubjectPublicKeyInfoDer<'_>> {
        Some(self.1.der())
    }
}

#[derive(Debug)]
struct EcdsaP256Signer(Arc<p256::ecdsa::SigningKey>);

impl Signer for EcdsaP256Signer {
    fn sign(&self, message: &[u8]) -> Result<Vec<u8>, Error> {
        let sig: p256::ecdsa::DerSignature = self
            .0
            .try_sign(message)
            .map_err(|e| Error::General(format!("ECDSA P-256 signing failed: {e}")))?;
        Ok(sig.as_bytes().to_vec())
    }

    fn scheme(&self) -> SignatureScheme {
        SignatureScheme::ECDSA_NISTP256_SHA256
    }
}

#[derive(Debug)]
struct EcdsaP384SigningKey(Arc<p384::ecdsa::SigningKey>, PublicKeySpki);

impl EcdsaP384SigningKey {
    fn from_der(der: &PrivateKeyDer<'static>) -> Result<Self, ()> {
        let key = match der {
            PrivateKeyDer::Pkcs8(k) => {
                p384::ecdsa::SigningKey::from_pkcs8_der(k.secret_pkcs8_der()).map_err(|_| ())?
            }
            // A SEC1 key is an ASN.1 `ECPrivateKey`, not a raw scalar.
            PrivateKeyDer::Sec1(k) => p384::ecdsa::SigningKey::from(
                p384::SecretKey::from_sec1_der(k.secret_sec1_der()).map_err(|_| ())?,
            ),
            _ => return Err(()),
        };
        let spki = PublicKeySpki::encode(key.verifying_key().to_public_key_der())?;
        Ok(Self(Arc::new(key), spki))
    }
}

impl SigningKey for EcdsaP384SigningKey {
    fn choose_scheme(&self, offered: &[SignatureScheme]) -> Option<Box<dyn Signer>> {
        offered
            .contains(&SignatureScheme::ECDSA_NISTP384_SHA384)
            .then(|| Box::new(EcdsaP384Signer(self.0.clone())) as Box<dyn Signer>)
    }

    fn algorithm(&self) -> SignatureAlgorithm {
        SignatureAlgorithm::ECDSA
    }

    fn public_key(&self) -> Option<SubjectPublicKeyInfoDer<'_>> {
        Some(self.1.der())
    }
}

#[derive(Debug)]
struct EcdsaP384Signer(Arc<p384::ecdsa::SigningKey>);

impl Signer for EcdsaP384Signer {
    fn sign(&self, message: &[u8]) -> Result<Vec<u8>, Error> {
        let sig: p384::ecdsa::DerSignature = self
            .0
            .try_sign(message)
            .map_err(|e| Error::General(format!("ECDSA P-384 signing failed: {e}")))?;
        Ok(sig.as_bytes().to_vec())
    }

    fn scheme(&self) -> SignatureScheme {
        SignatureScheme::ECDSA_NISTP384_SHA384
    }
}

// -------------------------------------------------------------------------
// RSA
// -------------------------------------------------------------------------

/// RSA schemes we can produce, in descending order of preference.
const RSA_SCHEMES: &[SignatureScheme] = &[
    SignatureScheme::RSA_PSS_SHA512,
    SignatureScheme::RSA_PSS_SHA384,
    SignatureScheme::RSA_PSS_SHA256,
    SignatureScheme::RSA_PKCS1_SHA512,
    SignatureScheme::RSA_PKCS1_SHA384,
    SignatureScheme::RSA_PKCS1_SHA256,
];

#[derive(Debug)]
struct RsaSigningKey(Arc<rsa::PrivateKey>, PublicKeySpki);

impl RsaSigningKey {
    fn from_der(der: &PrivateKeyDer<'static>) -> Result<Self, ()> {
        let key = match der {
            PrivateKeyDer::Pkcs8(k) => {
                rsa::PrivateKey::from_pkcs8_der(k.secret_pkcs8_der()).map_err(|_| ())?
            }
            PrivateKeyDer::Pkcs1(k) => {
                rsa::PrivateKey::from_pkcs1_der(k.secret_pkcs1_der()).map_err(|_| ())?
            }
            _ => return Err(()),
        };
        let spki = PublicKeySpki::encode(key.to_public_key().to_public_key_der())?;
        Ok(Self(Arc::new(key), spki))
    }
}

impl SigningKey for RsaSigningKey {
    fn choose_scheme(&self, offered: &[SignatureScheme]) -> Option<Box<dyn Signer>> {
        RSA_SCHEMES
            .iter()
            .find(|scheme| offered.contains(scheme))
            .map(|&scheme| {
                Box::new(RsaSigner {
                    key: self.0.clone(),
                    scheme,
                }) as Box<dyn Signer>
            })
    }

    fn algorithm(&self) -> SignatureAlgorithm {
        SignatureAlgorithm::RSA
    }

    fn public_key(&self) -> Option<SubjectPublicKeyInfoDer<'_>> {
        Some(self.1.der())
    }
}

#[derive(Debug)]
struct RsaSigner {
    key: Arc<rsa::PrivateKey>,
    scheme: SignatureScheme,
}

impl Signer for RsaSigner {
    fn sign(&self, message: &[u8]) -> Result<Vec<u8>, Error> {
        // These borrowed-key APIs retain RustCrypto's OS randomness and
        // blinding, and return the signature buffer directly.
        let sig = match self.scheme {
            SignatureScheme::RSA_PKCS1_SHA256 => {
                self.key.pkcs1v15_sign::<rsa::sha2::Sha256>(message)
            }
            SignatureScheme::RSA_PKCS1_SHA384 => {
                self.key.pkcs1v15_sign::<rsa::sha2::Sha384>(message)
            }
            SignatureScheme::RSA_PKCS1_SHA512 => {
                self.key.pkcs1v15_sign::<rsa::sha2::Sha512>(message)
            }
            SignatureScheme::RSA_PSS_SHA256 => self.key.pss_sign::<rsa::sha2::Sha256>(message),
            SignatureScheme::RSA_PSS_SHA384 => self.key.pss_sign::<rsa::sha2::Sha384>(message),
            SignatureScheme::RSA_PSS_SHA512 => self.key.pss_sign::<rsa::sha2::Sha512>(message),
            other => {
                return Err(Error::General(format!(
                    "moirai-crypto: unsupported RSA scheme {other:?}"
                )));
            }
        };
        sig.map_err(|e| Error::General(format!("RSA signing failed: {e}")))
    }

    fn scheme(&self) -> SignatureScheme {
        self.scheme
    }
}

#[cfg(test)]
mod tests {
    use p256::pkcs8::EncodePrivateKey as _;
    use rustls::pki_types::{PrivatePkcs8KeyDer, PrivateSec1KeyDer, alg_id};
    use rustls::sign::public_key_to_spki;

    use super::{PrivateKeyDer, any_supported_type};

    /// Both encodings of one key parse, and report rustls's own encoding of
    /// the key's `SubjectPublicKeyInfo`.
    fn assert_reports_spki(
        sec1: Vec<u8>,
        pkcs8: Vec<u8>,
        expected: &rustls::pki_types::SubjectPublicKeyInfoDer<'_>,
    ) {
        for der in [
            PrivateKeyDer::Sec1(PrivateSec1KeyDer::from(sec1)),
            PrivateKeyDer::Pkcs8(PrivatePkcs8KeyDer::from(pkcs8)),
        ] {
            let key = any_supported_type(&der).expect("supported key");
            assert_eq!(key.public_key().as_deref(), Some(&**expected));
        }
    }

    #[test]
    fn ecdsa_p256_keys_report_their_public_key() {
        let secret = p256::SecretKey::from_slice(&[7; 32]).expect("valid scalar");
        let point = secret.public_key().to_sec1_bytes();
        assert_reports_spki(
            secret.to_sec1_der().expect("sec1").to_vec(),
            secret.to_pkcs8_der().expect("pkcs8").as_bytes().to_vec(),
            &public_key_to_spki(&alg_id::ECDSA_P256, &point),
        );
    }

    #[test]
    fn ecdsa_p384_keys_report_their_public_key() {
        let secret = p384::SecretKey::from_slice(&[7; 48]).expect("valid scalar");
        let point = secret.public_key().to_sec1_bytes();
        assert_reports_spki(
            secret.to_sec1_der().expect("sec1").to_vec(),
            secret.to_pkcs8_der().expect("pkcs8").as_bytes().to_vec(),
            &public_key_to_spki(&alg_id::ECDSA_P384, &point),
        );
    }
}
