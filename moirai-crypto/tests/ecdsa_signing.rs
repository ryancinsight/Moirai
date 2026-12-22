#![cfg(feature = "provider")]

#[path = "support/ecdsa_signing.rs"]
mod signing;

use p256::ecdsa::signature::{Signer as _, Verifier as _};
use signing::{sign_p256, sign_p384};
fn decode(hex: &str) -> Vec<u8> {
    (0..hex.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap())
        .collect()
}
#[test]
fn nist_acvp_detecdsa_known_answers() {
    // Public NIST ACVP-Server c719d09ba78c58c8a2083f0967c23fafb2e088bc
    // DetECDSA SigGen FIPS186-5 groups 12/23/132/143; join by group and case ID.
    // The secrets here are published test scalars, never customer or TLS keys.
    let mut counts = [0, 0];
    macro_rules! check {
        ($curve:ident, $sign:ident, $bytes:literal, $d:ident, $message:ident, $r:ident, $s:ident, $id:ident) => {{
            let expected = $curve::ecdsa::Signature::from_scalars(
                <[u8; $bytes]>::try_from($r.as_slice()).unwrap(),
                <[u8; $bytes]>::try_from($s.as_slice()).unwrap(),
            )
            .unwrap()
            .to_der();
            let key = $curve::SecretKey::from_slice(&$d).unwrap();
            let reference = $curve::ecdsa::SigningKey::from_slice(&$d).unwrap();
            let observed = $sign(&key, &$message).unwrap();
            assert_eq!(observed, expected.as_bytes(), "{}", $id);
            assert_eq!($sign(&key, &$message).unwrap(), observed, "{}", $id);
            let mut changed = $message.clone();
            changed.push(0);
            let der = $curve::ecdsa::DerSignature::from_bytes(&observed).unwrap();
            let results = [
                reference.verifying_key().verify(&$message, &der),
                reference.verifying_key().verify(&changed, &der),
            ];
            assert_eq!(results.map(|out| out.is_ok()), [true, false], "{}", $id);
            let upstream: $curve::ecdsa::DerSignature = reference.sign(&$message);
            assert_eq!(upstream.as_bytes(), expected.as_bytes(), "{}", $id);
        }};
    }
    for line in include_str!("ecdsa-signing-reference.tsv").lines() {
        let fields: Vec<_> = line.split('\t').collect();
        let [id, curve, d, message, r, s] = fields.as_slice() else {
            panic!("fixture shape")
        };
        let (d, message, r, s) = (decode(d), decode(message), decode(r), decode(s));
        match *curve {
            "256" => {
                check!(p256, sign_p256, 32, d, message, r, s, id);
                counts[0] += 1;
            }
            "384" => {
                check!(p384, sign_p384, 48, d, message, r, s, id);
                counts[1] += 1;
            }
            _ => panic!("unsupported vector"),
        }
    }
    assert_eq!(counts, [11, 11]);
}
