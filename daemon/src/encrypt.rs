//! AES-256-GCM encryption for peer transfers and node-local checkpoint storage.
//!
//! Encryption generates each 96-bit IV inside OpenSSL via
//! `EVP_CTRL_AEAD_SET_IV_FIXED` + `EVP_CTRL_GCM_IV_GEN` so the IV construction
//! stays within the FIPS 140-3 (NIST SP 800-38D) module boundary.
use std::ffi::{c_int, c_void};
use std::fs::{self, File};
use std::io::Write;
use std::os::unix::fs::{FileExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

use anyhow::{Context, Result, ensure};
use foreign_types::ForeignType;
use openssl::cipher::Cipher;
use openssl::cipher_ctx::CipherCtx;
use openssl::error::ErrorStack;
use openssl::hash::{Hasher, MessageDigest};
use serde::{Deserialize, Serialize};

const FIXED_BYTES: usize = 4;
const NONCE_BYTES: usize = 12;
const TAG_BYTES: usize = 16;
const PIECE: usize = 1 << 24;
const SEAL_MAGIC: &[u8; 8] = b"SNPENC01";
const SEAL_HEADER_BYTES: usize = 16;
const FRAME_OVERHEAD: usize = NONCE_BYTES + TAG_BYTES;
const FRAME_BYTES: usize = 4 << 20;
const MAX_SEAL_WORKERS: usize = 16;

// OpenSSL EVP_CTRL_* constants (stable across OpenSSL 1.1/3.x/4.x, not
// re-exported by openssl-sys).
const EVP_CTRL_AEAD_SET_IV_FIXED: c_int = 0x12;
const EVP_CTRL_GCM_IV_GEN: c_int = 0x13;

pub struct TransferKey([u8; Self::BYTES]);

/// Node-local AES-256-GCM key for encrypting checkpoint files at rest.
pub struct StoreKey {
    key: TransferKey,
    id: String,
}

impl StoreKey {
    /// Generate an ephemeral per-boot key in memory.
    pub fn ephemeral() -> Result<Self> {
        Self::from_transfer_key(TransferKey::generate()?)
    }

    /// Load a 32-byte raw or 64-hex-character key from `path`.
    pub fn from_file(path: &Path) -> Result<Self> {
        let raw = fs::read(path)
            .with_context(|| format!("read store encryption key {}", path.display()))?;
        let bytes: [u8; TransferKey::BYTES] = if raw.len() == TransferKey::BYTES {
            raw.try_into().unwrap()
        } else {
            let text = std::str::from_utf8(&raw)
                .with_context(|| {
                    format!(
                        "store key {} must be 32 raw bytes or 64 hex chars",
                        path.display()
                    )
                })?
                .trim();
            let decoded = hex::decode(text)
                .with_context(|| format!("decode hex store key {}", path.display()))?;
            ensure!(
                decoded.len() == TransferKey::BYTES,
                "store key {} must be 32 bytes (got {})",
                path.display(),
                decoded.len()
            );
            decoded.try_into().unwrap()
        };
        Self::from_transfer_key(TransferKey::from_bytes(bytes))
    }

    fn from_transfer_key(key: TransferKey) -> Result<Self> {
        let mut hasher = Hasher::new(MessageDigest::sha256())?;
        hasher.update(b"snapshotd-store-key-id-v1")?;
        hasher.update(key.as_bytes())?;
        let digest = hasher.finish()?;
        let id = hex::encode(&digest[..8]);
        Ok(Self { key, id })
    }

    /// Stable non-secret fingerprint of this key, stored in `manifest.json`.
    pub fn key_id(&self) -> &str {
        &self.id
    }

    fn as_transfer_key(&self) -> &TransferKey {
        &self.key
    }
}

#[cfg(any(test, feature = "nixl"))]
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

#[cfg(any(test, feature = "nixl"))]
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
    #[cfg(any(test, feature = "nixl"))]
    pub fn encrypt(&mut self, place: Place, data: &mut [u8]) -> Result<Tag> {
        ensure!(data.len() == place.len, "the chunk is not its stated size");
        self.encrypt_aad(&place.bytes(), data)
    }

    fn encrypt_aad(&mut self, aad: &[u8], data: &mut [u8]) -> Result<Tag> {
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
        self.0.cipher_update(aad, None)?;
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
    #[cfg(any(test, feature = "nixl"))]
    pub fn decrypt(
        &mut self,
        key: &TransferKey,
        tag: &Tag,
        place: Place,
        data: &mut [u8],
    ) -> Result<()> {
        ensure!(data.len() == place.len, "the chunk is not its stated size");
        self.decrypt_aad(key, tag, &place.bytes(), data)
            .with_context(|| format!("the chunk at {place:?} is not what the sender encrypted"))
    }

    fn decrypt_aad(
        &mut self,
        key: &TransferKey,
        tag: &Tag,
        aad: &[u8],
        data: &mut [u8],
    ) -> Result<()> {
        self.0
            .decrypt_init(Some(Cipher::aes_256_gcm()), Some(&key.0), Some(&tag.nonce))?;
        self.0.cipher_update(aad, None)?;
        run(&mut self.0, data)?;
        self.0.set_tag(&tag.mac)?;
        self.0
            .cipher_final(&mut [])
            .ok()
            .context("AES-GCM authentication failed")?;
        Ok(())
    }
}

/// Whether a checkpoint-relative path holds sensitive process data that is
/// encrypted at rest (`img/*`, `runtime.tar`, `cache.tar`, and legacy shared-memory/log files). Metadata files such
/// as `manifest.json`, `img/cuinterpose-manifest.json`, and `dump.log` stay plaintext.
pub fn is_sealed_path(rel: &str) -> bool {
    rel == "server.log"
        || (rel.starts_with("img/") && rel != "img/cuinterpose-manifest.json")
        || rel.starts_with("shm/")
        || rel == "cache.tar"
        || rel == "runtime.tar"
}

fn seal_workers() -> usize {
    std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(8)
        .clamp(1, MAX_SEAL_WORKERS)
}

fn draw_worker_prefixes(count: usize) -> Result<Vec<u32>> {
    // Draw distinct random 4-byte fixed IV prefixes per worker so repeated
    // seal_dir calls under a persistent --store-key-file never collide.
    let mut prefixes = Vec::with_capacity(count);
    while prefixes.len() < count {
        let mut raw = [0u8; 4];
        openssl::rand::rand_bytes(&mut raw).context("generate seal worker prefix")?;
        let id = u32::from_be_bytes(raw);
        if !prefixes.contains(&id) {
            prefixes.push(id);
        }
    }
    Ok(prefixes)
}

fn path_hash(rel: &str) -> Result<[u8; 32]> {
    let mut hasher = Hasher::new(MessageDigest::sha256())?;
    hasher.update(rel.as_bytes())?;
    let digest = hasher.finish()?;
    let mut out = [0u8; 32];
    out.copy_from_slice(&digest);
    Ok(out)
}

fn frame_aad_from_hash(
    hash: &[u8; 32],
    frame_idx: u64,
    frame_len: usize,
    total_len: u64,
) -> [u8; 56] {
    let mut aad = [0u8; 56];
    aad[..32].copy_from_slice(hash);
    aad[32..40].copy_from_slice(&frame_idx.to_be_bytes());
    aad[40..48].copy_from_slice(&(frame_len as u64).to_be_bytes());
    aad[48..56].copy_from_slice(&total_len.to_be_bytes());
    aad
}

fn read_seal_header(file: &File) -> Result<u64> {
    let mut header = [0u8; SEAL_HEADER_BYTES];
    file.read_exact_at(&mut header, 0)
        .context("read encrypted file header")?;
    ensure!(
        &header[..8] == SEAL_MAGIC,
        "file is not in snapshotd encrypted format"
    );
    Ok(u64::from_be_bytes(header[8..16].try_into().unwrap()))
}

/// Plaintext byte length of a sealed file on disk.
#[cfg(any(test, feature = "nixl"))]
pub fn sealed_plaintext_len(file: &File) -> Result<u64> {
    read_seal_header(file)
}

fn sealing_file(src_path: &Path) -> Result<(PathBuf, File)> {
    // CRIU can emit both cuinterpose.json and cuinterpose.img. Replacing
    // their extensions gives parallel workers the same temporary path.
    // Create an exclusive sibling so no checkpoint payload is overwritten,
    // including a payload whose name happens to look like a temporary file.
    let path = src_path.with_file_name(format!(".snapshotd-sealing-{}", uuid::Uuid::new_v4()));
    let file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(&path)
        .with_context(|| format!("create encryption temporary file {}", path.display()))?;
    Ok((path, file))
}

fn seal_small_file(
    src_path: &Path,
    rel: &str,
    total_len: u64,
    enc: &mut WorkerEncryptor,
    buf: &mut Vec<u8>,
) -> Result<()> {
    let input = File::open(src_path)
        .with_context(|| format!("open {} for encryption", src_path.display()))?;
    let (tmp_path, mut output) = sealing_file(src_path)?;
    let res = (|| -> Result<()> {
        output.write_all(SEAL_MAGIC)?;
        output.write_all(&total_len.to_be_bytes())?;
        if total_len > 0 {
            let len = total_len as usize;
            let hash = path_hash(rel)?;
            buf.resize(FRAME_OVERHEAD + len, 0);
            input.read_exact_at(&mut buf[FRAME_OVERHEAD..FRAME_OVERHEAD + len], 0)?;
            let aad = frame_aad_from_hash(&hash, 0, len, total_len);
            let tag = enc.encrypt_aad(&aad, &mut buf[FRAME_OVERHEAD..FRAME_OVERHEAD + len])?;
            buf[..NONCE_BYTES].copy_from_slice(&tag.nonce);
            buf[NONCE_BYTES..FRAME_OVERHEAD].copy_from_slice(&tag.mac);
            output.write_all(&buf[..FRAME_OVERHEAD + len])?;
        }
        output.flush()?;
        Ok(())
    })();
    drop(input);
    drop(output);
    let res = res.and_then(|()| {
        fs::rename(&tmp_path, src_path)
            .with_context(|| format!("replace {} with encrypted file", src_path.display()))
    });
    if res.is_err() {
        let _ = fs::remove_file(&tmp_path);
    }
    res
}

fn seal_large_file(
    src_path: &Path,
    rel: &str,
    total_len: u64,
    key: &StoreKey,
    max_workers: usize,
) -> Result<()> {
    let input = File::open(src_path)
        .with_context(|| format!("open {} for encryption", src_path.display()))?;
    let frames = total_len.div_ceil(FRAME_BYTES as u64);
    let expected_len = SEAL_HEADER_BYTES as u64 + frames * FRAME_OVERHEAD as u64 + total_len;
    let (tmp_path, output) = sealing_file(src_path)?;

    let res = (|| -> Result<()> {
        output.set_len(expected_len)?;
        let mut header = [0u8; SEAL_HEADER_BYTES];
        header[..8].copy_from_slice(SEAL_MAGIC);
        header[8..16].copy_from_slice(&total_len.to_be_bytes());
        output.write_all_at(&header, 0)?;

        let hash = path_hash(rel)?;
        let workers = (frames as usize).min(max_workers).max(1);
        let prefixes = draw_worker_prefixes(workers)?;
        let next_frame = AtomicU64::new(0);
        let failed = AtomicBool::new(false);

        std::thread::scope(|scope| -> Result<()> {
            let handles: Vec<_> = prefixes
                .into_iter()
                .map(|worker_id| {
                    let input = &input;
                    let output = &output;
                    let next_frame = &next_frame;
                    let failed = &failed;
                    scope.spawn(move || -> Result<()> {
                        let mut enc = WorkerEncryptor::new(key.as_transfer_key(), worker_id)?;
                        let mut buf = vec![0u8; FRAME_OVERHEAD + FRAME_BYTES];
                        loop {
                            if failed.load(Ordering::Relaxed) {
                                return Ok(());
                            }
                            let frame_idx = next_frame.fetch_add(1, Ordering::Relaxed);
                            if frame_idx >= frames {
                                return Ok(());
                            }
                            let plain_offset = frame_idx * FRAME_BYTES as u64;
                            let len = (total_len - plain_offset).min(FRAME_BYTES as u64) as usize;
                            let disk_offset = SEAL_HEADER_BYTES as u64
                                + frame_idx * (FRAME_OVERHEAD + FRAME_BYTES) as u64;
                            let work = (|| -> Result<()> {
                                input.read_exact_at(
                                    &mut buf[FRAME_OVERHEAD..FRAME_OVERHEAD + len],
                                    plain_offset,
                                )?;
                                let aad = frame_aad_from_hash(&hash, frame_idx, len, total_len);
                                let tag = enc.encrypt_aad(
                                    &aad,
                                    &mut buf[FRAME_OVERHEAD..FRAME_OVERHEAD + len],
                                )?;
                                buf[..NONCE_BYTES].copy_from_slice(&tag.nonce);
                                buf[NONCE_BYTES..FRAME_OVERHEAD].copy_from_slice(&tag.mac);
                                output.write_all_at(&buf[..FRAME_OVERHEAD + len], disk_offset)?;
                                Ok(())
                            })();
                            if let Err(error) = work {
                                failed.store(true, Ordering::Relaxed);
                                return Err(error);
                            }
                        }
                    })
                })
                .collect();
            for handle in handles {
                handle
                    .join()
                    .map_err(|_| anyhow::anyhow!("seal frame worker panicked"))??;
            }
            Ok(())
        })
    })();

    drop(input);
    drop(output);
    let res = res.and_then(|()| {
        fs::rename(&tmp_path, src_path)
            .with_context(|| format!("replace {} with encrypted file", src_path.display()))
    });
    if res.is_err() {
        let _ = fs::remove_file(&tmp_path);
    }
    res
}

fn unseal_small_file(
    src_path: &Path,
    dst_path: &Path,
    rel: &str,
    key: &StoreKey,
    dec: &mut WorkerDecryptor,
    buf: &mut Vec<u8>,
) -> Result<()> {
    let input = File::open(src_path)
        .with_context(|| format!("open {} for decryption", src_path.display()))?;
    let file_len = input.metadata()?.len();
    let total_len = read_seal_header(&input)?;
    let frames = total_len.div_ceil(FRAME_BYTES as u64);
    let expected_len = SEAL_HEADER_BYTES as u64 + frames * FRAME_OVERHEAD as u64 + total_len;
    ensure!(
        file_len == expected_len,
        "encrypted file {} has size {file_len}, expected {expected_len}",
        src_path.display()
    );
    if let Some(parent) = dst_path.parent() {
        fs::create_dir_all(parent)?;
    }
    let mut output =
        File::create(dst_path).with_context(|| format!("create {}", dst_path.display()))?;
    if total_len > 0 {
        let hash = path_hash(rel)?;
        let mut disk_offset = SEAL_HEADER_BYTES as u64;
        let mut remaining = total_len;
        let mut frame_idx = 0u64;
        while remaining > 0 {
            let len = remaining.min(FRAME_BYTES as u64) as usize;
            buf.resize(FRAME_OVERHEAD + len, 0);
            input.read_exact_at(&mut buf[..FRAME_OVERHEAD + len], disk_offset)?;
            let tag = Tag {
                nonce: buf[..NONCE_BYTES].try_into().unwrap(),
                mac: buf[NONCE_BYTES..FRAME_OVERHEAD].try_into().unwrap(),
            };
            let aad = frame_aad_from_hash(&hash, frame_idx, len, total_len);
            dec.decrypt_aad(
                key.as_transfer_key(),
                &tag,
                &aad,
                &mut buf[FRAME_OVERHEAD..FRAME_OVERHEAD + len],
            )
            .with_context(|| format!("decrypt {rel} frame {frame_idx}"))?;
            output.write_all(&buf[FRAME_OVERHEAD..FRAME_OVERHEAD + len])?;
            disk_offset += (FRAME_OVERHEAD + len) as u64;
            remaining -= len as u64;
            frame_idx += 1;
        }
    }
    output.flush()?;
    Ok(())
}

fn unseal_large_file(
    src_path: &Path,
    dst_path: &Path,
    rel: &str,
    key: &StoreKey,
    max_workers: usize,
) -> Result<()> {
    let input = File::open(src_path)
        .with_context(|| format!("open {} for decryption", src_path.display()))?;
    let file_len = input.metadata()?.len();
    let total_len = read_seal_header(&input)?;
    let frames = total_len.div_ceil(FRAME_BYTES as u64);
    let expected_len = SEAL_HEADER_BYTES as u64 + frames * FRAME_OVERHEAD as u64 + total_len;
    ensure!(
        file_len == expected_len,
        "encrypted file {} has size {file_len}, expected {expected_len}",
        src_path.display()
    );
    if let Some(parent) = dst_path.parent() {
        fs::create_dir_all(parent)?;
    }
    let output =
        File::create(dst_path).with_context(|| format!("create {}", dst_path.display()))?;

    let res = (|| -> Result<()> {
        output.set_len(total_len)?;
        let hash = path_hash(rel)?;
        let workers = (frames as usize).min(max_workers).max(1);
        let next_frame = AtomicU64::new(0);
        let failed = AtomicBool::new(false);

        std::thread::scope(|scope| -> Result<()> {
            let handles: Vec<_> = (0..workers)
                .map(|_| {
                    let input = &input;
                    let output = &output;
                    let next_frame = &next_frame;
                    let failed = &failed;
                    scope.spawn(move || -> Result<()> {
                        let mut dec = WorkerDecryptor::new()?;
                        let mut buf = vec![0u8; FRAME_OVERHEAD + FRAME_BYTES];
                        loop {
                            if failed.load(Ordering::Relaxed) {
                                return Ok(());
                            }
                            let frame_idx = next_frame.fetch_add(1, Ordering::Relaxed);
                            if frame_idx >= frames {
                                return Ok(());
                            }
                            let plain_offset = frame_idx * FRAME_BYTES as u64;
                            let len = (total_len - plain_offset).min(FRAME_BYTES as u64) as usize;
                            let disk_offset = SEAL_HEADER_BYTES as u64
                                + frame_idx * (FRAME_OVERHEAD + FRAME_BYTES) as u64;
                            let work = (|| -> Result<()> {
                                input
                                    .read_exact_at(&mut buf[..FRAME_OVERHEAD + len], disk_offset)?;
                                let tag = Tag {
                                    nonce: buf[..NONCE_BYTES].try_into().unwrap(),
                                    mac: buf[NONCE_BYTES..FRAME_OVERHEAD].try_into().unwrap(),
                                };
                                let aad = frame_aad_from_hash(&hash, frame_idx, len, total_len);
                                dec.decrypt_aad(
                                    key.as_transfer_key(),
                                    &tag,
                                    &aad,
                                    &mut buf[FRAME_OVERHEAD..FRAME_OVERHEAD + len],
                                )
                                .with_context(|| format!("decrypt {rel} frame {frame_idx}"))?;
                                output.write_all_at(
                                    &buf[FRAME_OVERHEAD..FRAME_OVERHEAD + len],
                                    plain_offset,
                                )?;
                                Ok(())
                            })();
                            if let Err(error) = work {
                                failed.store(true, Ordering::Relaxed);
                                return Err(error);
                            }
                        }
                    })
                })
                .collect();
            for handle in handles {
                handle
                    .join()
                    .map_err(|_| anyhow::anyhow!("unseal frame worker panicked"))??;
            }
            Ok(())
        })
    })();

    drop(input);
    drop(output);
    if let Err(error) = res {
        let _ = fs::remove_file(dst_path);
        return Err(error);
    }
    Ok(())
}

/// Decrypt an arbitrary plaintext byte range `[offset, offset + out.len())`
/// from a sealed file without writing plaintext to disk.
#[cfg(any(test, feature = "nixl"))]
pub fn read_sealed_range(
    file: &File,
    rel: &str,
    key: &StoreKey,
    dec: &mut WorkerDecryptor,
    offset: u64,
    out: &mut [u8],
) -> Result<()> {
    if out.is_empty() {
        return Ok(());
    }
    let total_len = read_seal_header(file)?;
    ensure!(
        offset
            .checked_add(out.len() as u64)
            .is_some_and(|end| end <= total_len),
        "sealed read of {rel} at {offset}+{} exceeds plaintext length {total_len}",
        out.len()
    );
    let hash = path_hash(rel)?;
    let mut pos = offset;
    let mut written = 0usize;
    let mut scratch = Vec::new();
    while written < out.len() {
        let frame_idx = pos / FRAME_BYTES as u64;
        let in_frame = (pos % FRAME_BYTES as u64) as usize;
        let frame_start = frame_idx * FRAME_BYTES as u64;
        let frame_len = (total_len - frame_start).min(FRAME_BYTES as u64) as usize;
        let take = (frame_len - in_frame).min(out.len() - written);
        let disk_offset =
            SEAL_HEADER_BYTES as u64 + frame_idx * (FRAME_OVERHEAD + FRAME_BYTES) as u64;
        let aad = frame_aad_from_hash(&hash, frame_idx, frame_len, total_len);
        if in_frame == 0 && take == frame_len {
            let mut meta = [0u8; FRAME_OVERHEAD];
            file.read_exact_at(&mut meta, disk_offset)?;
            let tag = Tag {
                nonce: meta[..NONCE_BYTES].try_into().unwrap(),
                mac: meta[NONCE_BYTES..].try_into().unwrap(),
            };
            let dst = &mut out[written..written + frame_len];
            file.read_exact_at(dst, disk_offset + FRAME_OVERHEAD as u64)?;
            dec.decrypt_aad(key.as_transfer_key(), &tag, &aad, dst)
                .with_context(|| format!("decrypt {rel} frame {frame_idx}"))?;
        } else {
            scratch.resize(FRAME_OVERHEAD + frame_len, 0);
            file.read_exact_at(&mut scratch, disk_offset)?;
            let tag = Tag {
                nonce: scratch[..NONCE_BYTES].try_into().unwrap(),
                mac: scratch[NONCE_BYTES..FRAME_OVERHEAD].try_into().unwrap(),
            };
            let body = &mut scratch[FRAME_OVERHEAD..FRAME_OVERHEAD + frame_len];
            dec.decrypt_aad(key.as_transfer_key(), &tag, &aad, body)
                .with_context(|| format!("decrypt {rel} frame {frame_idx}"))?;
            out[written..written + take].copy_from_slice(&body[in_frame..in_frame + take]);
        }
        pos += take as u64;
        written += take;
    }
    Ok(())
}

fn collect_files(root: &Path, dir: &Path, out: &mut Vec<(PathBuf, String)>) -> Result<()> {
    if !dir.exists() {
        return Ok(());
    }
    for entry in fs::read_dir(dir).with_context(|| format!("read {}", dir.display()))? {
        let entry = entry?;
        let path = entry.path();
        let file_type = entry.file_type()?;
        if file_type.is_dir() {
            collect_files(root, &path, out)?;
        } else if file_type.is_file() {
            let rel = path
                .strip_prefix(root)
                .context("strip checkpoint prefix")?
                .to_string_lossy()
                .replace('\\', "/");
            out.push((path, rel));
        }
    }
    Ok(())
}

/// Encrypt all sensitive files selected by `is_sealed_path` in `dir` in place.
/// Small files (<= 1 frame) are encrypted in parallel across files; multi-frame
/// files (such as CRIU `pages-*.img`) are encrypted in parallel across 4 MiB frames.
pub fn seal_dir(dir: &Path, key: &StoreKey) -> Result<()> {
    let mut files = Vec::new();
    collect_files(dir, dir, &mut files)?;
    files.retain(|(_, rel)| is_sealed_path(rel));
    if files.is_empty() {
        return Ok(());
    }
    let mut small = Vec::new();
    let mut large = Vec::new();
    for (path, rel) in files {
        let len = fs::metadata(&path)
            .with_context(|| format!("stat {}", path.display()))?
            .len();
        if len > FRAME_BYTES as u64 {
            large.push((path, rel, len));
        } else {
            small.push((path, rel, len));
        }
    }
    let max_workers = seal_workers();
    if !small.is_empty() {
        let workers = small.len().min(max_workers);
        let prefixes = draw_worker_prefixes(workers)?;
        let next = AtomicUsize::new(0);
        let failed = AtomicBool::new(false);
        std::thread::scope(|scope| -> Result<()> {
            let handles: Vec<_> = prefixes
                .into_iter()
                .map(|worker_id| {
                    let small = &small;
                    let next = &next;
                    let failed = &failed;
                    scope.spawn(move || -> Result<()> {
                        let mut enc = WorkerEncryptor::new(key.as_transfer_key(), worker_id)?;
                        let mut buf = Vec::new();
                        loop {
                            if failed.load(Ordering::Relaxed) {
                                return Ok(());
                            }
                            let idx = next.fetch_add(1, Ordering::Relaxed);
                            let Some((path, rel, len)) = small.get(idx) else {
                                return Ok(());
                            };
                            if let Err(error) = seal_small_file(path, rel, *len, &mut enc, &mut buf)
                            {
                                failed.store(true, Ordering::Relaxed);
                                return Err(error);
                            }
                        }
                    })
                })
                .collect();
            for handle in handles {
                handle
                    .join()
                    .map_err(|_| anyhow::anyhow!("seal worker panicked"))??;
            }
            Ok(())
        })?;
    }
    for (path, rel, len) in large {
        seal_large_file(&path, &rel, len, key, max_workers)?;
    }
    Ok(())
}

/// Decrypt a sealed checkpoint directory `src` into `dst` (copying unsealed
/// metadata files like `manifest.json` verbatim). Multi-frame files are
/// decrypted in parallel across 4 MiB frames.
pub fn unseal_dir(src: &Path, dst: &Path, key: &StoreKey) -> Result<()> {
    fs::create_dir_all(dst).with_context(|| format!("create {}", dst.display()))?;
    let mut files = Vec::new();
    collect_files(src, src, &mut files)?;
    let mut small = Vec::new();
    let mut large = Vec::new();
    let single_frame_max = (SEAL_HEADER_BYTES + FRAME_OVERHEAD + FRAME_BYTES) as u64;
    for (path, rel) in files {
        if is_sealed_path(&rel) {
            let len = fs::metadata(&path)
                .with_context(|| format!("stat {}", path.display()))?
                .len();
            if len > single_frame_max {
                large.push((path, rel));
            } else {
                small.push((path, rel));
            }
        } else {
            let target = dst.join(&rel);
            if let Some(parent) = target.parent() {
                fs::create_dir_all(parent)?;
            }
            fs::copy(&path, &target)
                .with_context(|| format!("copy {} to {}", path.display(), target.display()))?;
        }
    }
    let max_workers = seal_workers();
    if !small.is_empty() {
        let workers = small.len().min(max_workers);
        let next = AtomicUsize::new(0);
        let failed = AtomicBool::new(false);
        std::thread::scope(|scope| -> Result<()> {
            let handles: Vec<_> = (0..workers)
                .map(|_| {
                    let small = &small;
                    let next = &next;
                    let failed = &failed;
                    scope.spawn(move || -> Result<()> {
                        let mut dec = WorkerDecryptor::new()?;
                        let mut buf = Vec::new();
                        loop {
                            if failed.load(Ordering::Relaxed) {
                                return Ok(());
                            }
                            let idx = next.fetch_add(1, Ordering::Relaxed);
                            let Some((path, rel)) = small.get(idx) else {
                                return Ok(());
                            };
                            let target = dst.join(rel);
                            if let Err(error) =
                                unseal_small_file(path, &target, rel, key, &mut dec, &mut buf)
                            {
                                failed.store(true, Ordering::Relaxed);
                                return Err(error);
                            }
                        }
                    })
                })
                .collect();
            for handle in handles {
                handle
                    .join()
                    .map_err(|_| anyhow::anyhow!("unseal worker panicked"))??;
            }
            Ok(())
        })?;
    }
    for (path, rel) in large {
        let target = dst.join(&rel);
        unseal_large_file(&path, &target, &rel, key, max_workers)?;
    }
    Ok(())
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

    #[test]
    fn seal_unseal_and_random_access_read_work_and_detect_tamper() {
        use crate::encrypt::{
            FRAME_BYTES, StoreKey, read_sealed_range, seal_dir, sealed_plaintext_len, unseal_dir,
        };
        use std::fs;

        let root = std::env::temp_dir().join(format!("snapshotd-seal-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let src = root.join("src");
        let dst = root.join("dst");
        fs::create_dir_all(src.join("img")).unwrap();
        fs::create_dir_all(src.join("shm")).unwrap();

        let big: Vec<u8> = (0..FRAME_BYTES + 12345)
            .map(|i| (i * 17 % 251) as u8)
            .collect();
        fs::write(src.join("img/pages-1.img"), &big).unwrap();
        fs::write(src.join("img/empty.img"), b"").unwrap();
        fs::write(src.join("shm/cache"), b"shared-mem-data").unwrap();
        fs::write(src.join("cache.tar"), b"compiled-cache-archive").unwrap();
        fs::write(src.join("server.log"), b"vllm started\n").unwrap();
        fs::write(src.join("manifest.json"), b"{\"root\":1}").unwrap();

        let key_file = root.join("key.hex");
        let key_bytes = [0x42u8; 32];
        fs::write(&key_file, format!("{}\n", hex::encode(key_bytes))).unwrap();
        let key = StoreKey::from_file(&key_file).unwrap();
        assert_eq!(key.key_id().len(), 16);

        seal_dir(&src, &key).unwrap();
        assert_eq!(
            fs::read(src.join("manifest.json")).unwrap(),
            b"{\"root\":1}"
        );
        assert_ne!(fs::read(src.join("server.log")).unwrap(), b"vllm started\n");

        assert_ne!(
            fs::read(src.join("cache.tar")).unwrap(),
            b"compiled-cache-archive"
        );

        // Random-access read across frame boundary.
        let sealed_file = fs::File::open(src.join("img/pages-1.img")).unwrap();
        assert_eq!(
            sealed_plaintext_len(&sealed_file).unwrap(),
            big.len() as u64
        );
        let mut dec = WorkerDecryptor::new().unwrap();
        let start = FRAME_BYTES - 500;
        let mut slice = vec![0u8; 2000];
        read_sealed_range(
            &sealed_file,
            "img/pages-1.img",
            &key,
            &mut dec,
            start as u64,
            &mut slice,
        )
        .unwrap();
        assert_eq!(slice, &big[start..start + 2000]);

        // Full unseal matches original bytes.
        unseal_dir(&src, &dst, &key).unwrap();
        assert_eq!(fs::read(dst.join("img/pages-1.img")).unwrap(), big);
        assert_eq!(
            fs::read(dst.join("cache.tar")).unwrap(),
            b"compiled-cache-archive"
        );
        assert_eq!(fs::read(dst.join("img/empty.img")).unwrap(), b"");
        assert_eq!(fs::read(dst.join("shm/cache")).unwrap(), b"shared-mem-data");
        assert_eq!(fs::read(dst.join("server.log")).unwrap(), b"vllm started\n");
        assert_eq!(
            fs::read(dst.join("manifest.json")).unwrap(),
            b"{\"root\":1}"
        );

        // Wrong key fails.
        let other = StoreKey::ephemeral().unwrap();
        assert!(unseal_dir(&src, &root.join("wrong"), &other).is_err());

        // Truncation (like e2e/run.sh condemn test) fails.
        fs::write(src.join("img/pages-1.img"), b"").unwrap();
        assert!(unseal_dir(&src, &root.join("trunc"), &key).is_err());

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn seal_round_trip_preserves_same_stem_and_temporary_looking_files() {
        use crate::encrypt::{FRAME_BYTES, StoreKey, seal_dir, unseal_dir};
        use std::fs;

        let root = std::env::temp_dir().join(format!(
            "snapshotd-seal-names-test-{}",
            uuid::Uuid::new_v4()
        ));
        let src = root.join("src");
        let dst = root.join("dst");
        fs::create_dir_all(src.join("img")).unwrap();
        let large = vec![0x5a; FRAME_BYTES + 123];
        let files: Vec<(&str, &[u8])> = vec![
            ("img/cuinterpose.json", b"shared CUDA metadata"),
            ("img/cuinterpose.img", b"CRIU plugin state"),
            ("img/cuinterpose.sealing", b"an actual checkpoint payload"),
            ("img/large.img", &large),
            ("img/large.sealing", &large),
        ];
        for (name, contents) in &files {
            fs::write(src.join(name), contents).unwrap();
        }

        let key = StoreKey::ephemeral().unwrap();
        seal_dir(&src, &key).unwrap();
        unseal_dir(&src, &dst, &key).unwrap();
        for (name, contents) in files {
            assert_eq!(fs::read(dst.join(name)).unwrap(), contents, "{name}");
        }
        assert_eq!(fs::read_dir(src.join("img")).unwrap().count(), 5);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn parallel_multi_frame_seal_unseal_round_trips_and_detects_mid_frame_tamper() {
        use crate::encrypt::{
            FRAME_BYTES, FRAME_OVERHEAD, SEAL_HEADER_BYTES, StoreKey, seal_dir, unseal_dir,
        };
        use std::fs;
        use std::os::unix::fs::FileExt;

        let root = std::env::temp_dir().join(format!(
            "snapshotd-parallel-seal-test-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&root);
        let src = root.join("src");
        let dst = root.join("dst");
        fs::create_dir_all(src.join("img")).unwrap();

        // 5 full 4 MiB frames + partial trailing frame to exercise multiple frame workers.
        let len = FRAME_BYTES * 5 + 7777;
        let plain: Vec<u8> = (0..len).map(|i| ((i * 29 + 7) % 251) as u8).collect();
        fs::write(src.join("img/pages-1.img"), &plain).unwrap();

        let key = StoreKey::ephemeral().unwrap();
        seal_dir(&src, &key).unwrap();
        unseal_dir(&src, &dst, &key).unwrap();
        assert_eq!(fs::read(dst.join("img/pages-1.img")).unwrap(), plain);

        // Flip a byte in frame 3 and verify unseal fails and removes partial output.
        let tampered_dst = root.join("tampered");
        let sealed_path = src.join("img/pages-1.img");
        let frame3_body = SEAL_HEADER_BYTES as u64
            + 3 * (FRAME_OVERHEAD + FRAME_BYTES) as u64
            + FRAME_OVERHEAD as u64
            + 123;
        let file = fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(&sealed_path)
            .unwrap();
        let mut b = [0u8; 1];
        file.read_exact_at(&mut b, frame3_body).unwrap();
        b[0] ^= 0xff;
        file.write_all_at(&b, frame3_body).unwrap();
        drop(file);

        assert!(unseal_dir(&src, &tampered_dst, &key).is_err());
        assert!(!tampered_dst.join("img/pages-1.img").exists());

        let _ = fs::remove_dir_all(&root);
    }
}
