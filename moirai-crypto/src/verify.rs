//! Certificate signature verification algorithms implemented with RustCrypto
//! (`p256`, `p384`, `rsa`), exposed as [`SignatureVerificationAlgorithm`]s.

use rsa::pkcs1::DecodeRsaPublicKey;
use rsa::pkcs8::AssociatedOid;
use rsa::sha2::{Digest, Sha256, Sha384, Sha512, digest::FixedOutputReset};
use rsa::signature::{Verifier as _, hazmat::PrehashVerifier as _};
use rsa::traits::PublicKeyParts as _;
use rustls::SignatureScheme;
use rustls::crypto::WebPkiSupportedAlgorithms;
use rustls::pki_types::{
    AlgorithmIdentifier, InvalidSignature, SignatureVerificationAlgorithm, alg_id,
};

/// Minimum accepted RSA modulus width in bits (matches webpki, ring, aws-lc-rs,
/// CA/B Forum BR §6.1.5, and NIST SP 800-131A).
const MIN_RSA_MODULUS_BITS: u32 = 2048;

/// The set of signature verification algorithms supported by this provider,
/// together with their mapping to TLS [`SignatureScheme`]s.
///
/// Cross-hash ECDSA combinations (`ECDSA_P256_SHA384`, `ECDSA_P384_SHA256`) are
/// included in `all` for X.509 certificate chains, matching webpki, and omitted
/// from `mapping` per RFC 8446.
pub static ALGORITHMS: WebPkiSupportedAlgorithms = WebPkiSupportedAlgorithms {
    all: &[
        ECDSA_P256_SHA256,
        ECDSA_P256_SHA384,
        ECDSA_P384_SHA256,
        ECDSA_P384_SHA384,
        RSA_PKCS1_SHA256,
        RSA_PKCS1_SHA384,
        RSA_PKCS1_SHA512,
        RSA_PSS_SHA256,
        RSA_PSS_SHA384,
        RSA_PSS_SHA512,
    ],
    mapping: &[
        (SignatureScheme::ECDSA_NISTP256_SHA256, &[ECDSA_P256_SHA256]),
        (SignatureScheme::ECDSA_NISTP384_SHA384, &[ECDSA_P384_SHA384]),
        (SignatureScheme::RSA_PSS_SHA256, &[RSA_PSS_SHA256]),
        (SignatureScheme::RSA_PSS_SHA384, &[RSA_PSS_SHA384]),
        (SignatureScheme::RSA_PSS_SHA512, &[RSA_PSS_SHA512]),
        (SignatureScheme::RSA_PKCS1_SHA256, &[RSA_PKCS1_SHA256]),
        (SignatureScheme::RSA_PKCS1_SHA384, &[RSA_PKCS1_SHA384]),
        (SignatureScheme::RSA_PKCS1_SHA512, &[RSA_PKCS1_SHA512]),
    ],
};

static ECDSA_P256_SHA256: &dyn SignatureVerificationAlgorithm = &EcdsaP256Sha256;
static ECDSA_P256_SHA384: &dyn SignatureVerificationAlgorithm = &EcdsaP256Sha384;
static ECDSA_P384_SHA256: &dyn SignatureVerificationAlgorithm = &EcdsaP384Sha256;
static ECDSA_P384_SHA384: &dyn SignatureVerificationAlgorithm = &EcdsaP384Sha384;
static RSA_PKCS1_SHA256: &dyn SignatureVerificationAlgorithm = &RsaPkcs1Sha256;
static RSA_PKCS1_SHA384: &dyn SignatureVerificationAlgorithm = &RsaPkcs1Sha384;
static RSA_PKCS1_SHA512: &dyn SignatureVerificationAlgorithm = &RsaPkcs1Sha512;
static RSA_PSS_SHA256: &dyn SignatureVerificationAlgorithm = &RsaPssSha256;
static RSA_PSS_SHA384: &dyn SignatureVerificationAlgorithm = &RsaPssSha384;
static RSA_PSS_SHA512: &dyn SignatureVerificationAlgorithm = &RsaPssSha512;

fn parse_rsa_public_key(public_key: &[u8]) -> Result<rsa::PublicKey, InvalidSignature> {
    let key = rsa::PublicKey::from_pkcs1_der(public_key).map_err(|_| InvalidSignature)?;
    if key.n().bit_width_vartime() < MIN_RSA_MODULUS_BITS {
        return Err(InvalidSignature);
    }
    Ok(key)
}

fn verify_rsa_pkcs1<D: Digest + AssociatedOid>(
    public_key: &[u8],
    message: &[u8],
    signature: &[u8],
) -> Result<(), InvalidSignature> {
    let key = parse_rsa_public_key(public_key)?;
    key.pkcs1v15_verify::<D>(message, signature)
        .map_err(|_| InvalidSignature)
}

fn verify_rsa_pss<D: Digest + FixedOutputReset>(
    public_key: &[u8],
    message: &[u8],
    signature: &[u8],
) -> Result<(), InvalidSignature> {
    let key = parse_rsa_public_key(public_key)?;
    key.pss_verify::<D>(message, signature)
        .map_err(|_| InvalidSignature)
}

#[derive(Debug)]
struct EcdsaP256Sha256;

impl SignatureVerificationAlgorithm for EcdsaP256Sha256 {
    fn verify_signature(
        &self,
        public_key: &[u8],
        message: &[u8],
        signature: &[u8],
    ) -> Result<(), InvalidSignature> {
        let key =
            p256::ecdsa::VerifyingKey::from_sec1_bytes(public_key).map_err(|_| InvalidSignature)?;
        let sig = p256::ecdsa::DerSignature::from_bytes(signature).map_err(|_| InvalidSignature)?;
        key.verify(message, &sig).map_err(|_| InvalidSignature)
    }

    fn public_key_alg_id(&self) -> AlgorithmIdentifier {
        alg_id::ECDSA_P256
    }

    fn signature_alg_id(&self) -> AlgorithmIdentifier {
        alg_id::ECDSA_SHA256
    }
}

#[derive(Debug)]
struct EcdsaP256Sha384;

impl SignatureVerificationAlgorithm for EcdsaP256Sha384 {
    fn verify_signature(
        &self,
        public_key: &[u8],
        message: &[u8],
        signature: &[u8],
    ) -> Result<(), InvalidSignature> {
        let key =
            p256::ecdsa::VerifyingKey::from_sec1_bytes(public_key).map_err(|_| InvalidSignature)?;
        let sig = p256::ecdsa::DerSignature::from_bytes(signature).map_err(|_| InvalidSignature)?;
        let digest = Sha384::digest(message);
        key.verify_prehash(&digest, &sig)
            .map_err(|_| InvalidSignature)
    }

    fn public_key_alg_id(&self) -> AlgorithmIdentifier {
        alg_id::ECDSA_P256
    }

    fn signature_alg_id(&self) -> AlgorithmIdentifier {
        alg_id::ECDSA_SHA384
    }
}

#[derive(Debug)]
struct EcdsaP384Sha256;

impl SignatureVerificationAlgorithm for EcdsaP384Sha256 {
    fn verify_signature(
        &self,
        public_key: &[u8],
        message: &[u8],
        signature: &[u8],
    ) -> Result<(), InvalidSignature> {
        let key =
            p384::ecdsa::VerifyingKey::from_sec1_bytes(public_key).map_err(|_| InvalidSignature)?;
        let sig = p384::ecdsa::DerSignature::from_bytes(signature).map_err(|_| InvalidSignature)?;
        let digest = Sha256::digest(message);
        key.verify_prehash(&digest, &sig)
            .map_err(|_| InvalidSignature)
    }

    fn public_key_alg_id(&self) -> AlgorithmIdentifier {
        alg_id::ECDSA_P384
    }

    fn signature_alg_id(&self) -> AlgorithmIdentifier {
        alg_id::ECDSA_SHA256
    }
}

#[derive(Debug)]
struct EcdsaP384Sha384;

impl SignatureVerificationAlgorithm for EcdsaP384Sha384 {
    fn verify_signature(
        &self,
        public_key: &[u8],
        message: &[u8],
        signature: &[u8],
    ) -> Result<(), InvalidSignature> {
        let key =
            p384::ecdsa::VerifyingKey::from_sec1_bytes(public_key).map_err(|_| InvalidSignature)?;
        let sig = p384::ecdsa::DerSignature::from_bytes(signature).map_err(|_| InvalidSignature)?;
        key.verify(message, &sig).map_err(|_| InvalidSignature)
    }

    fn public_key_alg_id(&self) -> AlgorithmIdentifier {
        alg_id::ECDSA_P384
    }

    fn signature_alg_id(&self) -> AlgorithmIdentifier {
        alg_id::ECDSA_SHA384
    }
}

#[derive(Debug)]
struct RsaPkcs1Sha256;

impl SignatureVerificationAlgorithm for RsaPkcs1Sha256 {
    fn verify_signature(
        &self,
        public_key: &[u8],
        message: &[u8],
        signature: &[u8],
    ) -> Result<(), InvalidSignature> {
        verify_rsa_pkcs1::<Sha256>(public_key, message, signature)
    }

    fn public_key_alg_id(&self) -> AlgorithmIdentifier {
        alg_id::RSA_ENCRYPTION
    }

    fn signature_alg_id(&self) -> AlgorithmIdentifier {
        alg_id::RSA_PKCS1_SHA256
    }
}

#[derive(Debug)]
struct RsaPkcs1Sha384;

impl SignatureVerificationAlgorithm for RsaPkcs1Sha384 {
    fn verify_signature(
        &self,
        public_key: &[u8],
        message: &[u8],
        signature: &[u8],
    ) -> Result<(), InvalidSignature> {
        verify_rsa_pkcs1::<Sha384>(public_key, message, signature)
    }

    fn public_key_alg_id(&self) -> AlgorithmIdentifier {
        alg_id::RSA_ENCRYPTION
    }

    fn signature_alg_id(&self) -> AlgorithmIdentifier {
        alg_id::RSA_PKCS1_SHA384
    }
}

#[derive(Debug)]
struct RsaPkcs1Sha512;

impl SignatureVerificationAlgorithm for RsaPkcs1Sha512 {
    fn verify_signature(
        &self,
        public_key: &[u8],
        message: &[u8],
        signature: &[u8],
    ) -> Result<(), InvalidSignature> {
        verify_rsa_pkcs1::<Sha512>(public_key, message, signature)
    }

    fn public_key_alg_id(&self) -> AlgorithmIdentifier {
        alg_id::RSA_ENCRYPTION
    }

    fn signature_alg_id(&self) -> AlgorithmIdentifier {
        alg_id::RSA_PKCS1_SHA512
    }
}

#[derive(Debug)]
struct RsaPssSha256;

impl SignatureVerificationAlgorithm for RsaPssSha256 {
    fn verify_signature(
        &self,
        public_key: &[u8],
        message: &[u8],
        signature: &[u8],
    ) -> Result<(), InvalidSignature> {
        verify_rsa_pss::<Sha256>(public_key, message, signature)
    }

    fn public_key_alg_id(&self) -> AlgorithmIdentifier {
        alg_id::RSA_ENCRYPTION
    }

    fn signature_alg_id(&self) -> AlgorithmIdentifier {
        alg_id::RSA_PSS_SHA256
    }
}

#[derive(Debug)]
struct RsaPssSha384;

impl SignatureVerificationAlgorithm for RsaPssSha384 {
    fn verify_signature(
        &self,
        public_key: &[u8],
        message: &[u8],
        signature: &[u8],
    ) -> Result<(), InvalidSignature> {
        verify_rsa_pss::<Sha384>(public_key, message, signature)
    }

    fn public_key_alg_id(&self) -> AlgorithmIdentifier {
        alg_id::RSA_ENCRYPTION
    }

    fn signature_alg_id(&self) -> AlgorithmIdentifier {
        alg_id::RSA_PSS_SHA384
    }
}

#[derive(Debug)]
struct RsaPssSha512;

impl SignatureVerificationAlgorithm for RsaPssSha512 {
    fn verify_signature(
        &self,
        public_key: &[u8],
        message: &[u8],
        signature: &[u8],
    ) -> Result<(), InvalidSignature> {
        verify_rsa_pss::<Sha512>(public_key, message, signature)
    }

    fn public_key_alg_id(&self) -> AlgorithmIdentifier {
        alg_id::RSA_ENCRYPTION
    }

    fn signature_alg_id(&self) -> AlgorithmIdentifier {
        alg_id::RSA_PSS_SHA512
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rsa::pkcs1::EncodeRsaPublicKey as _;
    use rsa::pkcs8::DecodePrivateKey as _;
    use rsa::signature::hazmat::PrehashSigner as _;
    use rustls::pki_types::{PrivateKeyDer, pem::PemObject as _};

    const RSA_MSG: &[u8] = b"moirai-rsa-min-bits";
    const PUB_1024_B64: &str = "MIGJAoGBAM3Qz6vJ0vsR5V7STW3yrOJTdNGxBJF4v96gkdIm1ZKpVTtwPEKJg12GeaAmIvk3AeoN8R3vhK8qBT5+YfVh2O6EuRVKqSjduBrBP8f0vIX36POwvar+g9IfS1yDEUAx+lXcKVRgxNX4JHt9IzKZwqZO8PAdIwsteUkRo062a6FTAgMBAAE=";
    const PKCS1_1024_B64: &str = "WeHhxOCEtODT9fruqu23PiwTIQY29BGdZ1ilDkhMl+iDl1rETYdv07vTriHdGZIzL+xbnis9/uFmfG8V4g8U5+ydAtZ/Roo9gvTxc1pnMJSE5iPDnmkPGeTGGPCy6amU7MxT83u9VuyMe+A7VBsSR7ZWyOYQ2YPC29893cRJbj8=";
    const PSS_1024_B64: &str = "OAtqBJzalyn7PHKW+fh+gOiCMBHXgq6xqqr9YWDh5OlN8k45SiHOCxALxE1jU+QyMQUWkLZPIiJusZNzVVEVNbT2M3DHIRNkU0Prxs4VIHF6KCtJ7unkRxjOw8qeGCCjBf9L8oKCA9g/17kCYmLUaz1xtNjrtmwu4qMIM6aPe0w=";
    const PUB_2047_B64: &str = "MIIBCQKCAQBO6pSzdMaXd6U6ESlSe2wGqJwOu645149SmWbAvtUGq5TlJpOpW8hD6pz64BGFEnNopihgQvmUKj3ucCPO8pZEhgId7soJgf2jSj2JJ7tuctXxJ+LMXD7wQ7dKCrWoMzINFnIEepml4Bv/0/8NVgLx0RchH6JrW+7YDf86YROlsRiOi+2f14JPUnCFtAC4p/3koDcylMceR3UvFo8g5G7/QUE+hU8vUu6OVsqBX5aOFp4yuPj8nYa2h0X/DD3wh2yagnm1P1d4daf9Oe8lQhe4TIMI4MpF2fXtixkDwphporfp/VbsRX7zhEl6tobrEaPezg75RmoQ4SrzUrdd6eHxAgMBAAE=";
    const PKCS1_2047_B64: &str = "Krs264yqVe6bR/593VxakL7eQ6WYRRajC5lNzlrLKZmpnNCN/jejN3cvaASh921vOGqZEc+2IrLlUNiy3Dr5o1dRsqM5UvhsuZrpZlLKKt8UyQINAJ5JX9NtV2DcgiqQf6raIWUldkRk0WNeAQg0KJRExSD5iceD4s/W0gwMgJgUAXjSpxJxWdg/q/D/4YG5U6Let526+sq/GsjBip9kDV9+8NqzWeRWtAd0TWZKdyTy2Z0DOFRBDTp8LuEg5JtUR1O2+8Qhy2OiUMcNXfipqtVSqPnwiiqrKUK61LDP7SlGk4bamSX4OiiYTHqLs8Gp1vEkdqCHj7QbMHy4vRDc3A==";
    const PSS_2047_B64: &str = "SJieG0GzVnTS9s1gEX45scbZZsfFtNPyu7XNr9z6wPV2mjpnUZGsoq3FQnfxwozgwaWiWRnJ4hfvep9JzOtRV81KXcAWSAvfBcHphkwkabrZcC9ud+Bo67ZIrTB6w/IKmRgrh+24ImVI7mCH62M2c4eZ2qQrGGvyF6xWi7QWysDOoiHnr4MptY/sBL6yVFH3nWLbVtSytGpSiJUlDzVnDoqZG+xNC7JNWlbKf7q5IcdsfXLfp3L7xac4EGUJlEVGJog3bTA0aYozDPd8mbN05CPpx6JGtneFDANTlioj5bJL9BHqRW47wRU8J5TVCbS64rkkwwvN6u7fVI6dUO9Q+g==";

    fn decode(b64: &str) -> Vec<u8> {
        crate::base64_decode(b64.as_bytes()).expect("valid base64 test fixture")
    }

    #[test]
    fn rsa_verifiers_reject_1024_and_2047_bit_keys_and_accept_2048_bit() {
        for (bits, pub_b64, pkcs1_b64, pss_b64) in [
            (1024u32, PUB_1024_B64, PKCS1_1024_B64, PSS_1024_B64),
            (2047u32, PUB_2047_B64, PKCS1_2047_B64, PSS_2047_B64),
        ] {
            let pub_der = decode(pub_b64);
            let pkcs1_sig = decode(pkcs1_b64);
            let pss_sig = decode(pss_b64);
            // Sanity-check that the fixture itself is cryptographically valid in `rsa`.
            let raw_key = rsa::PublicKey::from_pkcs1_der(&pub_der).expect("rsa parses fixture");
            assert_eq!(raw_key.n().bit_width_vartime(), bits);
            raw_key
                .pkcs1v15_verify::<Sha256>(RSA_MSG, &pkcs1_sig)
                .expect("fixture PKCS#1 signature is valid");
            raw_key
                .pss_verify::<Sha256>(RSA_MSG, &pss_sig)
                .expect("fixture PSS signature is valid");
            assert!(
                RSA_PKCS1_SHA256
                    .verify_signature(&pub_der, RSA_MSG, &pkcs1_sig)
                    .is_err()
            );
            assert!(
                RSA_PSS_SHA256
                    .verify_signature(&pub_der, RSA_MSG, &pss_sig)
                    .is_err()
            );
            assert!(
                RSA_PKCS1_SHA384
                    .verify_signature(&pub_der, RSA_MSG, &pkcs1_sig)
                    .is_err()
            );
            assert!(
                RSA_PKCS1_SHA512
                    .verify_signature(&pub_der, RSA_MSG, &pkcs1_sig)
                    .is_err()
            );
            assert!(
                RSA_PSS_SHA384
                    .verify_signature(&pub_der, RSA_MSG, &pss_sig)
                    .is_err()
            );
            assert!(
                RSA_PSS_SHA512
                    .verify_signature(&pub_der, RSA_MSG, &pss_sig)
                    .is_err()
            );
        }

        let fixture =
            PrivateKeyDer::from_pem_slice(include_bytes!("../../tests/fixtures/localhost-key.pem"))
                .expect("valid RSA 2048 fixture");
        let private = rsa::PrivateKey::from_pkcs8_der(fixture.secret_der()).expect("PKCS#8 RSA");
        let pub_der = private
            .to_public_key()
            .to_pkcs1_der()
            .expect("PKCS#1 public DER");
        let pkcs1_sig = private
            .pkcs1v15_sign::<Sha256>(RSA_MSG)
            .expect("PKCS#1 SHA-256 sign");
        let pss_sig = private
            .pss_sign::<Sha256>(RSA_MSG)
            .expect("PSS SHA-256 sign");
        RSA_PKCS1_SHA256
            .verify_signature(pub_der.as_bytes(), RSA_MSG, &pkcs1_sig)
            .expect("2048-bit RSA PKCS#1 accepted");
        RSA_PSS_SHA256
            .verify_signature(pub_der.as_bytes(), RSA_MSG, &pss_sig)
            .expect("2048-bit RSA PSS accepted");
    }

    #[test]
    fn cross_hash_ecdsa_verifiers_accept_valid_and_reject_tampered() {
        let mut p256_seed = [0u8; 32];
        p256_seed[31] = 1;
        let p256_sk = p256::ecdsa::SigningKey::from_bytes(&p256_seed.into()).expect("P-256 key");
        let p256_pk = p256_sk.verifying_key().to_sec1_point(false);
        let p256_digest = Sha384::digest(b"cross-hash");
        let p256_sig: p256::ecdsa::DerSignature =
            p256_sk.sign_prehash(&p256_digest).expect("P-256 SHA-384");
        ECDSA_P256_SHA384
            .verify_signature(p256_pk.as_bytes(), b"cross-hash", p256_sig.as_bytes())
            .expect("P-256 SHA-384 verifies");
        assert!(
            ECDSA_P256_SHA384
                .verify_signature(p256_pk.as_bytes(), b"tampered", p256_sig.as_bytes())
                .is_err()
        );
        let mut bad_p256 = p256_sig.as_bytes().to_vec();
        if let Some(last) = bad_p256.last_mut() {
            *last ^= 0xff;
        }
        assert!(
            ECDSA_P256_SHA384
                .verify_signature(p256_pk.as_bytes(), b"cross-hash", &bad_p256)
                .is_err()
        );

        let mut p384_seed = [0u8; 48];
        p384_seed[47] = 1;
        let p384_sk = p384::ecdsa::SigningKey::from_bytes(&p384_seed.into()).expect("P-384 key");
        let p384_pk = p384_sk.verifying_key().to_sec1_point(false);
        let p384_digest = Sha256::digest(b"cross-hash");
        let p384_sig: p384::ecdsa::DerSignature =
            p384_sk.sign_prehash(&p384_digest).expect("P-384 SHA-256");
        ECDSA_P384_SHA256
            .verify_signature(p384_pk.as_bytes(), b"cross-hash", p384_sig.as_bytes())
            .expect("P-384 SHA-256 verifies");
        assert!(
            ECDSA_P384_SHA256
                .verify_signature(p384_pk.as_bytes(), b"tampered", p384_sig.as_bytes())
                .is_err()
        );
        let mut bad_p384 = p384_sig.as_bytes().to_vec();
        if let Some(last) = bad_p384.last_mut() {
            *last ^= 0xff;
        }
        assert!(
            ECDSA_P384_SHA256
                .verify_signature(p384_pk.as_bytes(), b"cross-hash", &bad_p384)
                .is_err()
        );
    }
}
