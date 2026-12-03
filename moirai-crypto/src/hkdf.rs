//! TLS 1.3 HKDF over RustCrypto's SHA-256 and SHA-384 HMACs.

use std::marker::PhantomData;
use std::sync::LazyLock;

use hkdf::{GenericHkdf, HmacImpl};
use hmac::Hmac;
use hmac::digest::{Output, array::typenum::Unsigned};
use rustls::crypto::hmac::Tag;
use rustls::crypto::tls13::{Hkdf, HkdfExpander, OkmBlock, OutputLengthError};
use sha2::{Sha256, Sha384};

pub(super) static HKDF_SHA256: &dyn Hkdf = &TlsHkdf::<Hmac<Sha256>>(PhantomData);
pub(super) static HKDF_SHA384: &dyn Hkdf = &TlsHkdf::<Hmac<Sha384>>(PhantomData);

trait TlsHmac: HmacImpl + Send + Sync + 'static {
    fn early_expander() -> &'static GenericHkdf<Self>;
}

impl TlsHmac for Hmac<Sha256> {
    fn early_expander() -> &'static GenericHkdf<Self> {
        static EARLY: LazyLock<GenericHkdf<Hmac<Sha256>>> =
            LazyLock::new(|| GenericHkdf::new(None, &[0; 32]));
        &EARLY
    }
}

impl TlsHmac for Hmac<Sha384> {
    fn early_expander() -> &'static GenericHkdf<Self> {
        static EARLY: LazyLock<GenericHkdf<Hmac<Sha384>>> =
            LazyLock::new(|| GenericHkdf::new(None, &[0; 48]));
        &EARLY
    }
}

struct TlsHkdf<M>(PhantomData<M>);

impl<M: TlsHmac> Hkdf for TlsHkdf<M> {
    fn extract_from_zero_ikm(&self, salt: Option<&[u8]>) -> Box<dyn HkdfExpander> {
        match salt {
            // A full handshake starts from a public, fixed PRK. The boxed
            // zero-sized expander keeps the Rustls API without a heap allocation.
            None => Box::new(EarlyExpander::<M>(PhantomData)),
            Some(salt) => self.extract_from_secret(Some(salt), &Output::<M>::default()),
        }
    }

    fn extract_from_secret(&self, salt: Option<&[u8]>, secret: &[u8]) -> Box<dyn HkdfExpander> {
        let mut mac = M::new_from_slice(salt.unwrap_or(&Output::<M>::default()));
        mac.update(secret);
        Box::new(Expander::<M>(OkmBlock::new(&mac.finalize()), PhantomData))
    }

    fn expander_for_okm(&self, okm: &OkmBlock) -> Box<dyn HkdfExpander> {
        let prk = okm.as_ref();
        assert!(
            prk.len() >= M::OutputSize::USIZE,
            "PRK is shorter than the hash output"
        );
        Box::new(Expander::<M>(OkmBlock::new(prk), PhantomData))
    }

    fn hmac_sign(&self, key: &OkmBlock, message: &[u8]) -> Tag {
        let mut mac = M::new_from_slice(key.as_ref());
        mac.update(message);
        Tag::new(&mac.finalize())
    }
}

// Retain just the PRK in Rustls's zeroizing storage. The RustCrypto
// HMAC state and message buffer are needed only while expanding.
struct Expander<M>(OkmBlock, PhantomData<M>);

impl<M: HmacImpl> Expander<M> {
    fn prepare(&self) -> GenericHkdf<M> {
        GenericHkdf::from_prk(self.0.as_ref()).expect("PRK has valid length")
    }
}

impl<M: TlsHmac> HkdfExpander for Expander<M> {
    fn expand_slice(&self, info: &[&[u8]], output: &mut [u8]) -> Result<(), OutputLengthError> {
        self.prepare()
            .expand_multi_info(info, output)
            .map_err(|_| OutputLengthError)
    }

    fn expand_block(&self, info: &[&[u8]]) -> OkmBlock {
        expand_block(&self.prepare(), info)
    }

    fn hash_len(&self) -> usize {
        M::OutputSize::USIZE
    }
}

struct EarlyExpander<M>(PhantomData<M>);

impl<M: TlsHmac> HkdfExpander for EarlyExpander<M> {
    fn expand_slice(&self, info: &[&[u8]], output: &mut [u8]) -> Result<(), OutputLengthError> {
        M::early_expander()
            .expand_multi_info(info, output)
            .map_err(|_| OutputLengthError)
    }

    fn expand_block(&self, info: &[&[u8]]) -> OkmBlock {
        expand_block(M::early_expander(), info)
    }

    fn hash_len(&self) -> usize {
        M::OutputSize::USIZE
    }
}

fn expand_block<M: HmacImpl>(expander: &GenericHkdf<M>, info: &[&[u8]]) -> OkmBlock {
    let mut output = Output::<M>::default();
    expander
        .expand_multi_info(info, &mut output)
        .expect("HashLen output is always valid");
    OkmBlock::new(&output)
}

#[cfg(test)]
mod tests {
    use super::{GenericHkdf, HKDF_SHA256, HKDF_SHA384, Hmac, OkmBlock, Sha256, Sha384};

    #[test]
    fn early_expander_matches_extraction_with_explicit_zero_salt() {
        for (hkdf, hash_len) in [(HKDF_SHA256, 32), (HKDF_SHA384, 48)] {
            let salt = [0; 48];
            let early = hkdf.extract_from_zero_ikm(None);
            let explicit = hkdf.extract_from_zero_ikm(Some(&salt[..hash_len]));
            assert_eq!(early.hash_len(), hash_len);
            assert_eq!(std::mem::size_of_val(&*early), 0);

            let info: &[&[u8]] = &[b"tls13 ", b"derived"];
            assert_eq!(
                early.expand_block(info).as_ref(),
                explicit.expand_block(&[b"tls13 derived"]).as_ref()
            );
            let mut multi = [0; 97];
            let mut reference = [0; 97];
            early.expand_slice(info, &mut multi).unwrap();
            explicit.expand_slice(info, &mut reference).unwrap();
            assert_eq!(multi, reference);

            let mut long = vec![0; hash_len * 255 + 1];
            assert!(early.expand_slice(info, &mut long).is_err());
        }
    }

    #[test]
    fn salted_expansion_matches_rfc_5869() {
        let ikm = [0x0b; 22];
        let salt = std::array::from_fn::<_, 13, _>(|i| u8::try_from(i).unwrap());
        let info: &[&[u8]] = &[
            &[0xf0, 0xf1, 0xf2],
            &[0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8, 0xf9],
        ];
        let mut output = [0; 42];
        HKDF_SHA256
            .extract_from_secret(Some(&salt), &ikm)
            .expand_slice(info, &mut output)
            .unwrap();
        assert_eq!(
            output,
            [
                0x3c, 0xb2, 0x5f, 0x25, 0xfa, 0xac, 0xd5, 0x7a, 0x90, 0x43, 0x4f, 0x64, 0xd0, 0x36,
                0x2f, 0x2a, 0x2d, 0x2d, 0x0a, 0x90, 0xcf, 0x1a, 0x5a, 0x4c, 0x5d, 0xb0, 0x2d, 0x56,
                0xec, 0xc4, 0xc5, 0xbf, 0x34, 0x00, 0x72, 0x08, 0xd5, 0xb8, 0x87, 0x18, 0x58, 0x65,
            ]
        );
    }

    #[test]
    fn expander_keeps_the_full_prk() {
        let prk = [0x52; 64];
        let info: &[&[u8]] = &[b"tls13 ", b"derived"];
        let key = OkmBlock::new(&prk);
        let mut expected256 = [0; 32];
        let mut expected384 = [0; 48];
        GenericHkdf::<Hmac<Sha256>>::from_prk(&prk)
            .unwrap()
            .expand_multi_info(info, &mut expected256)
            .unwrap();
        GenericHkdf::<Hmac<Sha384>>::from_prk(&prk)
            .unwrap()
            .expand_multi_info(info, &mut expected384)
            .unwrap();
        assert_eq!(
            HKDF_SHA256
                .expander_for_okm(&key)
                .expand_block(info)
                .as_ref(),
            expected256
        );
        assert_eq!(
            HKDF_SHA384
                .expander_for_okm(&key)
                .expand_block(info)
                .as_ref(),
            expected384
        );
    }
}
