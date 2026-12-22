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
        der.map(|document| Self(document.into_vec().into_boxed_slice()))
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
    use p256::pkcs8::DecodePrivateKey as _;
    use p256::pkcs8::EncodePrivateKey as _;
    use rustls::pki_types::pem::PemObject as _;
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

    /// A SEC1 `ECPrivateKey` (RFC 5915) with the optional curve parameters
    /// and public key each present or absent, encoded by hand so the test
    /// covers the shapes other tools emit (OpenSSL writes both; some HSM and
    /// JOSE exports write neither).
    fn sec1_der(
        scalar: &[u8],
        curve_oid: &[u8],
        point: &[u8],
        params: bool,
        public: bool,
    ) -> Vec<u8> {
        fn tlv(tag: u8, body: &[u8]) -> Vec<u8> {
            assert!(body.len() <= 0xff, "test DER bodies stay under 256 bytes");
            let mut out = vec![tag];
            if body.len() < 0x80 {
                out.push(body.len() as u8);
            } else {
                out.extend([0x81, body.len() as u8]);
            }
            out.extend_from_slice(body);
            out
        }
        let mut body = vec![0x02, 0x01, 0x01];
        body.extend(tlv(0x04, scalar));
        if params {
            body.extend(tlv(0xa0, &tlv(0x06, curve_oid)));
        }
        if public {
            let mut bits = vec![0x00];
            bits.extend_from_slice(point);
            body.extend(tlv(0xa1, &tlv(0x03, &bits)));
        }
        tlv(0x30, &body)
    }

    /// Every SEC1 shape of one key parses and reports the same public key.
    fn assert_sec1_shapes(
        scalar: &[u8],
        curve_oid: &[u8],
        point: &[u8],
        expected: &rustls::pki_types::SubjectPublicKeyInfoDer<'_>,
    ) {
        for (params, public) in [(false, false), (true, false), (false, true), (true, true)] {
            let der = PrivateKeyDer::Sec1(PrivateSec1KeyDer::from(sec1_der(
                scalar, curve_oid, point, params, public,
            )));
            let key = any_supported_type(&der).unwrap_or_else(|_| {
                panic!("SEC1 key with params={params}, public key={public} must parse")
            });
            assert_eq!(key.public_key().as_deref(), Some(&**expected));
        }
    }

    const P256_OID: &[u8] = &[0x2a, 0x86, 0x48, 0xce, 0x3d, 0x03, 0x01, 0x07];
    const P384_OID: &[u8] = &[0x2b, 0x81, 0x04, 0x00, 0x22];

    #[test]
    fn ecdsa_p256_sec1_shapes_parse() {
        let secret = p256::SecretKey::from_slice(&[9; 32]).expect("valid scalar");
        let point = secret.public_key().to_sec1_bytes();
        assert_sec1_shapes(
            &secret.to_bytes(),
            P256_OID,
            &point,
            &public_key_to_spki(&alg_id::ECDSA_P256, &point),
        );
    }

    #[test]
    fn ecdsa_p384_sec1_shapes_parse() {
        let secret = p384::SecretKey::from_slice(&[9; 48]).expect("valid scalar");
        let point = secret.public_key().to_sec1_bytes();
        assert_sec1_shapes(
            &secret.to_bytes(),
            P384_OID,
            &point,
            &public_key_to_spki(&alg_id::ECDSA_P384, &point),
        );
    }

    /// A SEC1 key whose embedded public key belongs to another scalar is
    /// rejected rather than loaded with a public key it does not match.
    #[test]
    fn sec1_key_with_foreign_public_key_is_rejected() {
        let secret = p256::SecretKey::from_slice(&[9; 32]).expect("valid scalar");
        let other = p256::SecretKey::from_slice(&[10; 32]).expect("valid scalar");
        let foreign = other.public_key().to_sec1_bytes();
        let der = PrivateKeyDer::Sec1(PrivateSec1KeyDer::from(sec1_der(
            &secret.to_bytes(),
            P256_OID,
            &foreign,
            true,
            true,
        )));
        assert!(any_supported_type(&der).is_err());
    }

    /// The PKCS#8 and PKCS#1 forms of one RSA key report rustls's own
    /// `rsaEncryption` encoding of its public key.
    #[test]
    fn rsa_keys_report_their_public_key() {
        use rsa::pkcs1::{EncodeRsaPrivateKey as _, EncodeRsaPublicKey as _};

        let fixture =
            PrivateKeyDer::from_pem_slice(include_bytes!("../../tests/fixtures/localhost-key.pem"))
                .expect("fixture key");
        let private = rsa::PrivateKey::from_pkcs8_der(fixture.secret_der()).expect("RSA fixture");
        let public = private
            .to_public_key()
            .to_pkcs1_der()
            .expect("pkcs1 public key");
        let expected = public_key_to_spki(&alg_id::RSA_ENCRYPTION, public.as_bytes());
        let pkcs1 = PrivateKeyDer::Pkcs1(
            private
                .to_pkcs1_der()
                .expect("pkcs1 private key")
                .as_bytes()
                .to_vec()
                .into(),
        );
        for der in [fixture, pkcs1] {
            let key = any_supported_type(&der).expect("supported RSA key");
            assert_eq!(key.public_key().as_deref(), Some(&*expected));
        }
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
