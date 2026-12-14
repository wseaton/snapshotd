//! Immutable checkpoint compatibility identity, independent of the workload platform.
use serde::{Deserialize, Serialize};

pub const MODEL_DIGEST: &str = "snapshot.llm-d.ai/model-digest";
pub(crate) const FORMAT: u32 = 1;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Fingerprint {
    pub format: u32,
    pub image: String,
    pub configuration: String,
    /// Operator-declared digest of an immutable model artifact, or `none`.
    pub model: String,
}

pub(crate) fn digest(value: &str) -> bool {
    value.strip_prefix("sha256:").is_some_and(|hash| {
        hash.len() == 64
            && hash
                .bytes()
                .all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c))
    })
}

impl Fingerprint {
    pub fn valid(&self) -> bool {
        self.format == FORMAT
            && digest(&self.image)
            && digest(&self.configuration)
            && (self.model == "none" || digest(&self.model))
    }
}
