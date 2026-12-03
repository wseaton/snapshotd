//! AES-256-GCM over a checkpoint's chunks on their way between nodes.
//!
//! Encryption generates each 96-bit IV inside OpenSSL via
//! `EVP_CTRL_AEAD_SET_IV_FIXED` + `EVP_CTRL_GCM_IV_GEN` so the IV construction
//! stays within the FIPS 140-3 (NIST SP 800-38D) module boundary.
use std::ffi::{c_int, c_void};

use anyhow::{Context, Result, ensure};
use foreign_types::ForeignType;
use openssl::cipher::Cipher;
use openssl::cipher_ctx::CipherCtx;
use openssl::error::ErrorStack;
use serde::{Deserialize, Serialize};

const FIXED_BYTES: usize = 4;
const NONCE_BYTES: usize = 12;
const TAG_BYTES: usize = 16;
const PIECE: usize = 1 << 24;

// OpenSSL EVP_CTRL_* constants (stable across OpenSSL 1.1/3.x/4.x, not
// re-exported by openssl-sys).
const EVP_CTRL_AEAD_SET_IV_FIXED: c_int = 0x12;
const EVP_CTRL_GCM_IV_GEN: c_int = 0x13;

pub struct TransferKey([u8; Self::BYTES]);

#[derive(Clone, Copy, Debug)]
pub struct Place {
    pub file: usize,
    pub offset: u64,
    pub len: usize,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct Tag {
    nonce: [u8; NONCE_BYTES],
    mac: [u8; TAG_BYTES],
}

impl Place {
    fn bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[..8].copy_from_slice(&(self.file as u64).to_be_bytes());
        bytes[8..16].copy_from_slice(&self.offset.to_be_bytes());
        bytes[16..].copy_from_slice(&(self.len as u64).to_be_bytes());
        bytes
    }
}

fn run(context: &mut CipherCtx, data: &mut [u8]) -> Result<()> {
    for piece in data.chunks_mut(PIECE) {
        let len = piece.len();
        ensure!(
            context.cipher_update_inplace(piece, len)? == len,
            "the cipher held bytes back"
        );
    }
    Ok(())
}

/// Reusable OpenSSL encryption context for one transfer worker thread.
///
/// Each worker must be created with a distinct `worker_id` under `key`;
/// OpenSSL uses `worker_id` as the 4-byte fixed IV prefix and generates and
/// increments the 8-byte invocation field inside the FIPS module.
pub struct WorkerEncryptor(CipherCtx);

impl WorkerEncryptor {
    pub fn new(key: &TransferKey, worker_id: u32) -> Result<Self> {
        let mut ctx = CipherCtx::new()?;
        ctx.encrypt_init(Some(Cipher::aes_256_gcm()), Some(&key.0), None)?;
        let fixed = worker_id.to_be_bytes();
        // SAFETY: `ctx` is an initialized AES-256-GCM encryption context and
        // `fixed` points to `FIXED_BYTES` (4) readable bytes.
        let rc = unsafe {
            openssl_sys::EVP_CIPHER_CTX_ctrl(
                ctx.as_ptr(),
                EVP_CTRL_AEAD_SET_IV_FIXED,
                FIXED_BYTES as c_int,
                fixed.as_ptr() as *mut c_void,
            )
        };
        if rc <= 0 {
            return Err(ErrorStack::get()).context("set AES-GCM fixed IV field");
        }
        Ok(Self(ctx))
    }

    /// Encrypt `data` in place with `place` as AAD, generating the next IV
    /// inside OpenSSL.
    pub fn encrypt(&mut self, place: Place, data: &mut [u8]) -> Result<Tag> {
        ensure!(data.len() == place.len, "the chunk is not its stated size");
        let mut nonce = [0u8; NONCE_BYTES];
        // SAFETY: `self.0` is an initialized AES-256-GCM encryption context
        // with a fixed IV prefix set, and `nonce` has space for `NONCE_BYTES`.
        let rc = unsafe {
            openssl_sys::EVP_CIPHER_CTX_ctrl(
                self.0.as_ptr(),
                EVP_CTRL_GCM_IV_GEN,
                NONCE_BYTES as c_int,
                nonce.as_mut_ptr() as *mut c_void,
            )
        };
        if rc <= 0 {
            return Err(ErrorStack::get()).context("generate AES-GCM IV");
        }
        self.0.cipher_update(&place.bytes(), None)?;
        run(&mut self.0, data)?;
        self.0.cipher_final(&mut [])?;
        let mut mac = [0; TAG_BYTES];
        self.0.tag(&mut mac)?;
        Ok(Tag { nonce, mac })
    }
}

/// Reusable OpenSSL decryption context for one transfer worker thread.
pub struct WorkerDecryptor(CipherCtx);

impl WorkerDecryptor {
    pub fn new() -> Result<Self> {
        Ok(Self(CipherCtx::new()?))
    }

    /// Decrypt and authenticate `data` in place under `key`.
    /// On error, `data` contains unauthenticated plaintext and must be discarded.
    pub fn decrypt(
        &mut self,
        key: &TransferKey,
        tag: &Tag,
        place: Place,
        data: &mut [u8],
    ) -> Result<()> {
        ensure!(data.len() == place.len, "the chunk is not its stated size");
        self.0
            .decrypt_init(Some(Cipher::aes_256_gcm()), Some(&key.0), Some(&tag.nonce))?;
        self.0.cipher_update(&place.bytes(), None)?;
        run(&mut self.0, data)?;
        self.0.set_tag(&tag.mac)?;
        self.0
            .cipher_final(&mut [])
            .ok()
            .with_context(|| format!("the chunk at {place:?} is not what the sender encrypted"))?;
        Ok(())
    }
}

impl TransferKey {
    pub const BYTES: usize = 32;

    pub fn generate() -> Result<Self> {
        let mut key = [0; Self::BYTES];
        openssl::rand::rand_bytes(&mut key).context("generate a transfer key")?;
        Ok(Self(key))
    }

    pub fn from_bytes(key: [u8; Self::BYTES]) -> Self {
        Self(key)
    }

    pub fn as_bytes(&self) -> &[u8; Self::BYTES] {
        &self.0
    }

    /// Encrypt `data` in place with `place` as AAD using a fresh worker context.
    #[cfg(test)]
    pub fn encrypt(&self, worker_id: u32, place: Place, data: &mut [u8]) -> Result<Tag> {
        WorkerEncryptor::new(self, worker_id)?.encrypt(place, data)
    }

    /// Decrypt and authenticate `data` in place. On error, `data` contains
    /// unauthenticated plaintext and must be discarded.
    #[cfg(test)]
    pub fn decrypt(&self, tag: &Tag, place: Place, data: &mut [u8]) -> Result<()> {
        WorkerDecryptor::new()?.decrypt(self, tag, place, data)
    }
}

#[cfg(test)]
mod tests {
    use crate::encrypt::{PIECE, Place, TransferKey, WorkerDecryptor, WorkerEncryptor};

    fn chunk(len: usize) -> (Place, Vec<u8>) {
        let place = Place {
            file: 3,
            offset: 1 << 33,
            len,
        };
        (place, (0..len).map(|i| (i * 31 % 251) as u8).collect())
    }

    #[test]
    fn an_encrypted_chunk_decrypts_to_what_it_was() {
        let key = TransferKey::generate().unwrap();
        let mut enc = WorkerEncryptor::new(&key, 7).unwrap();
        let mut dec = WorkerDecryptor::new().unwrap();
        for len in [0, 1, 4096, PIECE + 12345] {
            let (place, plain) = chunk(len);
            let mut data = plain.clone();
            let tag = enc.encrypt(place, &mut data).unwrap();
            assert_eq!(&tag.nonce[..4], &7u32.to_be_bytes());
            assert!(len < 16 || data != plain, "{len} bytes left in the clear");
            let tag = serde_json::from_str(&serde_json::to_string(&tag).unwrap()).unwrap();
            let same_key = TransferKey::from_bytes(*key.as_bytes());
            dec.decrypt(&same_key, &tag, place, &mut data).unwrap();
            assert_eq!(data, plain, "{len} bytes");
        }
    }

    #[test]
    fn a_chunk_decrypts_only_with_its_key_place_and_bytes() {
        let key = TransferKey::generate().unwrap();
        let (place, plain) = chunk(4096);
        let mut enc = WorkerEncryptor::new(&key, 1).unwrap();
        let mut encrypted = plain.clone();
        let tag = enc.encrypt(place, &mut encrypted).unwrap();

        let other = TransferKey::generate().unwrap();
        assert!(other.decrypt(&tag, place, &mut encrypted.clone()).is_err());

        for moved in [
            Place { file: 4, ..place },
            Place {
                offset: place.offset + 4096,
                ..place
            },
        ] {
            assert!(key.decrypt(&tag, moved, &mut encrypted.clone()).is_err());
        }
        assert!(
            key.decrypt(
                &tag,
                Place { len: 4095, ..place },
                &mut encrypted[..4095].to_vec()
            )
            .is_err()
        );

        let mut flipped = encrypted.clone();
        flipped[2000] ^= 1;
        assert!(key.decrypt(&tag, place, &mut flipped).is_err());

        let mut again = plain.clone();
        let later = enc.encrypt(place, &mut again).unwrap();
        assert_ne!(later.nonce, tag.nonce, "two encryptions reused one nonce");
        assert_ne!(again, encrypted, "two encryptions gave one ciphertext");
        assert!(key.decrypt(&later, place, &mut encrypted.clone()).is_err());

        key.decrypt(&tag, place, &mut encrypted).unwrap();
        assert_eq!(encrypted, plain);
    }

    #[test]
    fn a_chunk_of_the_wrong_size_is_not_encrypted() {
        let key = TransferKey::generate().unwrap();
        let (place, mut data) = chunk(64);
        assert!(key.encrypt(1, place, &mut data[..63]).is_err());
    }

    #[test]
    fn worker_ciphers_reuse_context_across_chunks_and_after_errors() {
        let key = TransferKey::generate().unwrap();
        let mut enc = WorkerEncryptor::new(&key, 0).unwrap();
        let mut dec = WorkerDecryptor::new().unwrap();

        let (p1, plain1) = chunk(4096);
        let mut buf1 = plain1.clone();
        let tag1 = enc.encrypt(p1, &mut buf1).unwrap();

        let mut bad = buf1.clone();
        bad[0] ^= 1;
        assert!(dec.decrypt(&key, &tag1, p1, &mut bad).is_err());

        dec.decrypt(&key, &tag1, p1, &mut buf1).unwrap();
        assert_eq!(buf1, plain1);

        let (p2, plain2) = chunk(8192);
        let mut buf2 = plain2.clone();
        let tag2 = enc.encrypt(p2, &mut buf2).unwrap();
        assert_ne!(tag1.nonce, tag2.nonce);
        dec.decrypt(&key, &tag2, p2, &mut buf2).unwrap();
        assert_eq!(buf2, plain2);
    }
}
