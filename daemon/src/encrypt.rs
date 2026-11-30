//! AES-256-GCM over a checkpoint's chunks on their way between nodes.
use anyhow::{Context, Result, ensure};
use openssl::cipher::Cipher;
use openssl::cipher_ctx::CipherCtx;
use serde::{Deserialize, Serialize};

const NONCE_BYTES: usize = 12;
const TAG_BYTES: usize = 16;
const PIECE: usize = 1 << 24;

pub struct TransferKey([u8; Self::BYTES]);

#[derive(Clone, Copy, Debug)]
pub struct Place {
    pub file: usize,
    pub offset: u64,
    pub len: usize,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct Tag {
    counter: u64,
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

/// Reusable OpenSSL cipher context for one transfer worker thread.
pub struct WorkerCipher(CipherCtx);

impl WorkerCipher {
    pub fn new() -> Result<Self> {
        Ok(Self(CipherCtx::new()?))
    }

    /// Encrypt `data` in place under `key` with `place` as AAD.
    /// `counter` must not repeat under `key`.
    pub fn encrypt(
        &mut self,
        key: &TransferKey,
        counter: u64,
        place: Place,
        data: &mut [u8],
    ) -> Result<Tag> {
        ensure!(data.len() == place.len, "the chunk is not its stated size");
        self.0.encrypt_init(
            Some(Cipher::aes_256_gcm()),
            Some(&key.0),
            Some(&TransferKey::nonce(counter)),
        )?;
        self.0.cipher_update(&place.bytes(), None)?;
        run(&mut self.0, data)?;
        self.0.cipher_final(&mut [])?;
        let mut mac = [0; TAG_BYTES];
        self.0.tag(&mut mac)?;
        Ok(Tag { counter, mac })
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
        self.0.decrypt_init(
            Some(Cipher::aes_256_gcm()),
            Some(&key.0),
            Some(&TransferKey::nonce(tag.counter)),
        )?;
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

    fn nonce(counter: u64) -> [u8; NONCE_BYTES] {
        let mut nonce = [0; NONCE_BYTES];
        nonce[NONCE_BYTES - 8..].copy_from_slice(&counter.to_be_bytes());
        nonce
    }

    /// Encrypt `data` in place with `place` as AAD. `counter` must not repeat
    /// under this key.
    #[cfg(test)]
    pub fn encrypt(&self, counter: u64, place: Place, data: &mut [u8]) -> Result<Tag> {
        WorkerCipher::new()?.encrypt(self, counter, place, data)
    }

    /// Decrypt and authenticate `data` in place. On error, `data` contains
    /// unauthenticated plaintext and must be discarded.
    #[cfg(test)]
    pub fn decrypt(&self, tag: &Tag, place: Place, data: &mut [u8]) -> Result<()> {
        WorkerCipher::new()?.decrypt(self, tag, place, data)
    }
}

#[cfg(test)]
mod tests {
    use crate::encrypt::{PIECE, Place, TransferKey, WorkerCipher};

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
        for len in [0, 1, 4096, PIECE + 12345] {
            let (place, plain) = chunk(len);
            let mut data = plain.clone();
            let tag = key.encrypt(7, place, &mut data).unwrap();
            assert!(len < 16 || data != plain, "{len} bytes left in the clear");
            let tag = serde_json::from_str(&serde_json::to_string(&tag).unwrap()).unwrap();
            let same_key = TransferKey::from_bytes(*key.as_bytes());
            same_key.decrypt(&tag, place, &mut data).unwrap();
            assert_eq!(data, plain, "{len} bytes");
        }
    }

    #[test]
    fn a_chunk_decrypts_only_with_its_key_place_and_bytes() {
        let key = TransferKey::generate().unwrap();
        let (place, plain) = chunk(4096);
        let mut encrypted = plain.clone();
        let tag = key.encrypt(1, place, &mut encrypted).unwrap();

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
        let later = key.encrypt(2, place, &mut again).unwrap();
        assert_ne!(again, encrypted, "two counters gave one ciphertext");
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
    fn worker_cipher_reuses_context_across_chunks_and_after_errors() {
        let key = TransferKey::generate().unwrap();
        let mut enc = WorkerCipher::new().unwrap();
        let mut dec = WorkerCipher::new().unwrap();

        let (p1, plain1) = chunk(4096);
        let mut buf1 = plain1.clone();
        let tag1 = enc.encrypt(&key, 1, p1, &mut buf1).unwrap();

        let mut bad = buf1.clone();
        bad[0] ^= 1;
        assert!(dec.decrypt(&key, &tag1, p1, &mut bad).is_err());

        dec.decrypt(&key, &tag1, p1, &mut buf1).unwrap();
        assert_eq!(buf1, plain1);

        let (p2, plain2) = chunk(8192);
        let mut buf2 = plain2.clone();
        let tag2 = enc.encrypt(&key, 2, p2, &mut buf2).unwrap();
        dec.decrypt(&key, &tag2, p2, &mut buf2).unwrap();
        assert_eq!(buf2, plain2);
    }
}
