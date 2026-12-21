#![cfg(feature = "provider")]

use moirai_crypto::provider;
use rustls::SignatureScheme;
use rustls::pki_types::{PrivateKeyDer, PrivatePkcs8KeyDer};

fn decode(input: &str) -> Vec<u8> {
    assert_eq!(input.len() % 2, 0);
    (0..input.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&input[i..i + 2], 16).expect("fixed fixture hex"))
        .collect()
}

#[test]
fn ecdsa_matches_external_reference_vectors() {
    // NIST ACVP sample c719d09 (FIPS186-5 SigVer, group 8);
    // deterministic signature vectors from RFC 6979 appendices A.2.5–6.
    let provider = provider();
    let mut checked = 0;
    let mut signed = 0;
    for line in include_str!("ecdsa-reference.tsv").lines() {
        let mut fields = line.split('\t');
        let id = fields.next().unwrap();
        let scheme = match fields.next().unwrap() {
            "256" => SignatureScheme::ECDSA_NISTP256_SHA256,
            "384" => SignatureScheme::ECDSA_NISTP384_SHA384,
            _ => panic!("{id}: unsupported fixture curve"),
        };
        let expected: bool = fields.next().unwrap().parse().unwrap();
        let public = decode(fields.next().unwrap());
        let message = decode(fields.next().unwrap());
        let signature = decode(fields.next().unwrap());
        let (_, algorithms) = provider
            .signature_verification_algorithms
            .mapping
            .iter()
            .find(|(candidate, _)| *candidate == scheme)
            .expect("advertised suite");
        assert_eq!(
            algorithms[0]
                .verify_signature(&public, &message, &signature)
                .is_ok(),
            expected,
            "{id}: verification",
        );
        if expected {
            let mut trailing = signature.clone();
            trailing.push(0);
            for malformed in [
                &trailing[..],
                &signature[..signature.len() - 1],
                &[0x30, 6, 2, 1, 0, 2, 1, 1],
                &[0x30, 6, 2, 1, 1, 2, 1, 0],
                &[0x30, 6, 2, 1, 0x80, 2, 1, 1],
                &[0x30, 7, 2, 2, 0, 1, 2, 1, 1],
            ] {
                assert!(
                    algorithms[0]
                        .verify_signature(&public, &message, malformed)
                        .is_err(),
                    "{id}: invalid DER or scalar",
                );
            }
        }
        checked += 1;
        if let Some(key) = fields.next() {
            let key = PrivateKeyDer::Pkcs8(PrivatePkcs8KeyDer::from(decode(key)));
            let key = provider.key_provider.load_private_key(key).expect(id);
            let signer = key.choose_scheme(&[scheme]).expect(id);
            assert_eq!(
                signer.sign(&message).expect(id),
                signature,
                "{id}: deterministic signing"
            );
            signed += 1;
        }
        assert!(fields.next().is_none(), "{id}: unexpected fixture column");
    }
    assert_eq!((checked, signed), (9, 2));
}

#[test]
fn verifies_rustcrypto_signatures_across_curves_and_message_lengths() {
    use rsa::signature::{Signer as _, Verifier as _};

    macro_rules! exercise {
        ($curve:ident, $bytes:literal, $scheme:ident) => {{
            let (_, algorithms) = provider()
                .signature_verification_algorithms
                .mapping
                .iter()
                .find(|(scheme, _)| *scheme == SignatureScheme::$scheme)
                .expect("advertised suite");
            for i in 1_u8..=64 {
                let mut d = [0; $bytes];
                d[$bytes - 1] = i;
                let signing = $curve::ecdsa::SigningKey::from_slice(&d).unwrap();
                let public = signing.verifying_key().to_sec1_bytes();
                let message = vec![i; usize::from(i) * 3];
                let signature: $curve::ecdsa::DerSignature = signing.sign(&message);
                let mut changed_message = message.clone();
                changed_message[0] ^= 1;
                let valid = algorithms[0].verify_signature(&public, &message, signature.as_bytes());
                let invalid =
                    algorithms[0].verify_signature(&public, &changed_message, signature.as_bytes());
                let observed = [valid, invalid].map(|result| result.is_ok());
                let reference = [&message, &changed_message].map(|candidate| {
                    signing
                        .verifying_key()
                        .verify(candidate, &signature)
                        .is_ok()
                });
                assert_eq!(reference, [true, false], "reference controls for key {i}");
                assert_eq!(observed, reference, "Moirai verifier for key {i}");
            }
        }};
    }

    exercise!(p256, 32, ECDSA_NISTP256_SHA256);
    exercise!(p384, 48, ECDSA_NISTP384_SHA384);
}
