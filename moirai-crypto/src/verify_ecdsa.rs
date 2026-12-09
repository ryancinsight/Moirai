//! ECDSA verification for the TLS provider's two fixed curve/digest pairs.
//!
//! Uses the existing curve backend for group arithmetic and the existing DER
//! decoder. No private key or nonce is handled here.

use p256::pkcs8::der::{Reader as _, SliceReader, asn1::UintRef};
use sha2::Digest as _;

use elliptic_curve::{
    ff::{Field, PrimeField},
    group::Group as _,
    ops::{MulByGeneratorVartime as _, Reduce},
    point::AffineCoordinates as _,
};
use rustls::pki_types::InvalidSignature;

fn components<const N: usize>(sig: &[u8]) -> Result<([u8; N], [u8; N]), InvalidSignature> {
    fn pad<const N: usize>(value: &[u8]) -> Result<[u8; N], InvalidSignature> {
        let mut bytes = [0; N];
        let start = N.checked_sub(value.len()).ok_or(InvalidSignature)?;
        bytes[start..].copy_from_slice(value);
        Ok(bytes)
    }

    let mut reader = SliceReader::new(sig).map_err(|_| InvalidSignature)?;
    let (r, s) = reader
        .sequence(|reader| {
            let r: UintRef<'_> = reader.decode()?;
            let s: UintRef<'_> = reader.decode()?;
            Ok::<_, p256::pkcs8::der::Error>((r.as_bytes(), s.as_bytes()))
        })
        .map_err(|_| InvalidSignature)?;
    reader.finish().map_err(|_| InvalidSignature)?;
    Ok((pad(r)?, pad(s)?))
}

// FIPS 186-5 §6.4.2. All operands are public. The digest widths
// here equal the group order bit widths: there is no truncation step.
macro_rules! verify_for {
    ($name:ident, $curve:ident, $digest:ty, $bytes:literal) => {
        pub(super) fn $name(
            key: &[u8],
            message: &[u8],
            signature: &[u8],
        ) -> Result<(), InvalidSignature> {
            use $curve::{FieldBytes, ProjectivePoint, PublicKey, Scalar};

            let q = PublicKey::from_sec1_bytes(key)
                .map_err(|_| InvalidSignature)?
                .to_projective();
            let (r, s) = components::<$bytes>(signature)?;
            let r = Option::from(Scalar::from_repr(r.into())).ok_or(InvalidSignature)?;
            let s: Scalar = Option::from(Scalar::from_repr(s.into())).ok_or(InvalidSignature)?;
            if bool::from(Scalar::is_zero(&r)) {
                return Err(InvalidSignature);
            }
            let inv = Option::<Scalar>::from(s.invert_vartime()).ok_or(InvalidSignature)?;
            let digest: FieldBytes = <$digest>::digest(message);
            let z = <Scalar as Reduce<FieldBytes>>::reduce(&digest);
            let point =
                ProjectivePoint::mul_by_generator_and_mul_add_vartime(&(z * inv), &(r * inv), &q);
            if bool::from(point.is_identity()) {
                return Err(InvalidSignature);
            }
            let x = point.to_affine().x();
            if <Scalar as Reduce<FieldBytes>>::reduce(&x) == r {
                Ok(())
            } else {
                Err(InvalidSignature)
            }
        }
    };
}

verify_for!(verify_p256, p256, sha2::Sha256, 32);
verify_for!(verify_p384, p384, sha2::Sha384, 48);
