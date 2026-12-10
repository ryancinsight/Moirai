//! Test-only prototype for the TLS provider's ECDSA signer.
//! FIPS 186-5 §6.4.1 and Appendix A.3.3, RFC 6979 §3.2.

use elliptic_curve::{
    NonZeroScalar,
    ff::{Field as _, PrimeField as _},
    group::Group as _,
    ops::{Invert as _, Reduce},
    point::AffineCoordinates as _,
};
use hmac::{KeyInit as _, Mac as _, SimpleHmac};
use p256::pkcs8::der::{Encode as _, Error as DerError, SliceWriter, asn1::UintRef};
use sha2::Digest as _;
use zeroize::Zeroizing;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SigningError {
    NonceLimit,
    ZeroSignatureComponent,
    Der,
}

impl From<DerError> for SigningError {
    fn from(_: DerError) -> Self {
        Self::Der
    }
}

fn der_signature(r: &[u8], s: &[u8]) -> Result<Vec<u8>, SigningError> {
    let r = UintRef::new(r)?;
    let s = UintRef::new(s)?;
    let mut bytes = [0; 104];
    let mut writer = SliceWriter::new(&mut bytes);
    writer.sequence((r.encoded_len()? + s.encoded_len()?)?, |writer| {
        r.encode(writer)?;
        s.encode(writer)
    })?;
    Ok(writer.finish()?.to_vec())
}

macro_rules! sign_for {
    ($name:ident, $curve:ident, $curve_type:ident, $digest:ty, $bytes:literal) => {
        pub fn $name(key: &$curve::SecretKey, message: &[u8]) -> Result<Vec<u8>, SigningError> {
            use $curve::{FieldBytes, ProjectivePoint, Scalar, $curve_type};
            fn mac(key: &[u8], parts: &[&[u8]]) -> Zeroizing<[u8; $bytes]> {
                let mut h = SimpleHmac::<$digest>::new_from_slice(key)
                    .expect("HMAC accepts any key length");
                for part in parts {
                    h.update(part);
                }
                Zeroizing::new(h.finalize().into_bytes().into())
            }

            // Both supported digests have exactly the order's bit width. Reduce for bits2octets;
            // do not reduce a nonce candidate, which must be rejected when outside [1, n).
            let z = <Scalar as Reduce<FieldBytes>>::reduce(&<$digest>::digest(message));
            let z_bytes = z.to_repr();
            let d_bytes = Zeroizing::new(<[u8; $bytes]>::from(key.to_bytes()));
            let d = Zeroizing::new(key.to_nonzero_scalar());
            let mut v = Zeroizing::new([1; $bytes]);
            let mut k = mac(&[0; $bytes], &[&v[..], &[0], &d_bytes[..], &z_bytes]);
            v = mac(&k[..], &[&v[..]]);
            k = mac(&k[..], &[&v[..], &[1], &d_bytes[..], &z_bytes]);
            v = mac(&k[..], &[&v[..]]);

            // A deterministic nonce rejection is allowed. Bound the loop and fail closed.
            for _ in 0..128 {
                v = mac(&k[..], &[&v[..]]);
                if let Some(nonce) = Option::<NonZeroScalar<$curve_type>>::from(
                    NonZeroScalar::from_repr((*v).into()),
                ) {
                    let nonce = Zeroizing::new(nonce);
                    let inverse = Zeroizing::new(nonce.invert());
                    let x = ProjectivePoint::mul_by_generator(&*nonce).to_affine().x();
                    let r = <Scalar as Reduce<FieldBytes>>::reduce(&x);
                    let s = **inverse * (z + r * d.as_ref());
                    // FIPS 186-5 deterministic ECDSA reports failure, rather than signing with
                    // another nonce, if either component is zero.
                    if bool::from(r.is_zero() | s.is_zero()) {
                        return Err(SigningError::ZeroSignatureComponent);
                    }
                    return der_signature(&r.to_repr(), &s.to_repr());
                }
                k = mac(&k[..], &[&v[..], &[0]]);
                v = mac(&k[..], &[&v[..]]);
            }
            Err(SigningError::NonceLimit)
        }
    };
}

sign_for!(sign_p256, p256, NistP256, sha2::Sha256, 32);
sign_for!(sign_p384, p384, NistP384, sha2::Sha384, 48);
