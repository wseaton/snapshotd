//! Platform-independent authorization contract and bearer parsing.
use crate::store::RevisionKey;
use std::collections::BTreeMap;

#[derive(Debug, thiserror::Error)]
pub enum AccessError {
    #[error("authentication failed: {0}")]
    Authentication(&'static str),
    #[error("authorization service unavailable")]
    Unavailable,
    #[error("access denied")]
    Forbidden,
    #[error("{user} may not read checkpoint {revision}: {reason}")]
    Denied {
        user: String,
        revision: String,
        reason: String,
    },
    #[error("ask whether {user} may read {revision}")]
    Review {
        user: String,
        revision: String,
        #[source]
        source: Box<dyn std::error::Error + Send + Sync>,
    },
}

/// A principal verified by the configured authority.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Subject {
    pub user: String,
    pub groups: Vec<String>,
    pub uid: Option<String>,
    pub extra: Option<BTreeMap<String, Vec<String>>>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Verdict {
    Allowed,
    Denied(String),
}

pub fn bearer(header: Option<&str>) -> Result<&str, AccessError> {
    header
        .and_then(|header| header.strip_prefix("Bearer "))
        .filter(|token| {
            !token.is_empty() && token.len() <= 16384 && !token.chars().any(char::is_whitespace)
        })
        .ok_or(AccessError::Authentication("bearer token required"))
}

/// Resource permission understood by every authority. Empty scope means host-wide.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Permission {
    pub namespace: String,
    pub resource: String,
    pub subresource: Option<String>,
    pub name: Option<String>,
    pub verb: String,
}

pub fn permission(
    namespace: &str,
    resource: &str,
    subresource: Option<&str>,
    name: Option<&str>,
    verb: &str,
) -> Permission {
    Permission {
        namespace: namespace.into(),
        resource: resource.into(),
        subresource: subresource.map(str::to_string),
        name: name.map(str::to_string),
        verb: verb.into(),
    }
}

/// Authentication and authorization stay mandatory when changing platforms.
#[tonic::async_trait]
pub trait Authorizer: Send + Sync {
    async fn authenticate(&self, token: &str, audience: &str) -> Result<Subject, AccessError>;
    async fn require(&self, subject: &Subject, permission: Permission) -> Result<(), AccessError>;
    async fn may_read(
        &self,
        subject: &Subject,
        revision: &RevisionKey,
    ) -> Result<Verdict, AccessError>;
}
