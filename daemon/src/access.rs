//! Who may read a checkpoint, decided by the API server's authorizer.
//!
//! A revision `<namespace>/<workload>/<hash>` is the namespaced
//! pseudo-resource `checkpoints.snapshot.llm-d.ai`, named after the workload,
//! in its namespace. A Role grants `get` on it like on any other resource:
//!
//! ```yaml
//! rules:
//!   - apiGroups: [snapshot.llm-d.ai]
//!     resources: [checkpoints]
//!     resourceNames: [qwen3-8b]   # optional: one workload only
//!     verbs: [get]
//! ```
use k8s_openapi::api::authentication::v1::{TokenReview, TokenReviewSpec};
use k8s_openapi::api::authorization::v1::{
    ResourceAttributes, SubjectAccessReview, SubjectAccessReviewSpec, SubjectAccessReviewStatus,
};
use kube::api::{Api, PostParams};
use std::collections::BTreeMap;
use std::time::Duration;

use crate::store::RevisionKey;

pub const GROUP: &str = "snapshot.llm-d.ai";
pub const RESOURCE: &str = "checkpoints";
const VERB: &str = "get";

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
        source: Box<kube::Error>,
    },
}

/// Someone who wants a checkpoint, as the API server knows them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Subject {
    pub user: String,
    pub groups: Vec<String>,
    pub uid: Option<String>,
    pub extra: Option<BTreeMap<String, Vec<String>>>,
}

impl Subject {
    /// The user and groups the API server gives a ServiceAccount's token.
    pub fn service_account(namespace: &str, name: &str) -> Self {
        Self {
            user: format!("system:serviceaccount:{namespace}:{name}"),
            uid: None,
            extra: None,
            groups: vec![
                "system:serviceaccounts".to_string(),
                format!("system:serviceaccounts:{namespace}"),
                "system:authenticated".to_string(),
            ],
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Verdict {
    Allowed,
    Denied(String),
}

/// The review that asks whether `subject` may read `revision`.
pub fn review(subject: &Subject, revision: &RevisionKey) -> SubjectAccessReview {
    SubjectAccessReview {
        spec: SubjectAccessReviewSpec {
            user: Some(subject.user.clone()),
            uid: subject.uid.clone(),
            extra: subject.extra.clone(),
            groups: Some(subject.groups.clone()),
            resource_attributes: Some(ResourceAttributes {
                group: Some(GROUP.to_string()),
                resource: Some(RESOURCE.to_string()),
                verb: Some(VERB.to_string()),
                namespace: Some(revision.namespace().to_string()),
                name: Some(revision.workload().name().to_string()),
                ..Default::default()
            }),
            ..Default::default()
        },
        ..Default::default()
    }
}

/// An answer without a status, or one that is not an allow, is a denial.
pub fn verdict(status: Option<SubjectAccessReviewStatus>) -> Verdict {
    let Some(status) = status else {
        return Verdict::Denied("the API server returned no decision".to_string());
    };
    if status.allowed
        && status.denied != Some(true)
        && status
            .evaluation_error
            .as_ref()
            .is_none_or(|error| error.is_empty())
    {
        return Verdict::Allowed;
    }
    let reason = status.reason.filter(|reason| !reason.is_empty());
    let error = status.evaluation_error.filter(|error| !error.is_empty());
    Verdict::Denied(match (reason, error) {
        (Some(reason), Some(error)) => format!("{reason}; {error}"),
        (Some(reason), None) => reason,
        (None, Some(error)) => error,
        (None, None) => format!("no RBAC rule grants {VERB} on {RESOURCE}.{GROUP}"),
    })
}

/// Whether `subject` may read `revision`. An error means the API server
/// could not be asked, which callers treat as a denial.
pub async fn may_read(
    client: &kube::Client,
    subject: &Subject,
    revision: &RevisionKey,
) -> Result<Verdict, AccessError> {
    let answered = Api::<SubjectAccessReview>::all(client.clone())
        .create(&PostParams::default(), &review(subject, revision))
        .await
        .map_err(|source| AccessError::Review {
            user: subject.user.clone(),
            revision: revision.to_string(),
            source: Box::new(source),
        })?;
    Ok(verdict(answered.status))
}

/// Authenticate a bounded bearer token directly with the API server. Proxy headers
/// never establish a principal, and a token for another API audience is refused.
pub async fn authenticate(
    client: &kube::Client,
    token: &str,
    audience: &str,
) -> Result<Subject, AccessError> {
    if token.is_empty() || token.len() > 16384 || token.chars().any(char::is_whitespace) {
        return Err(AccessError::Authentication(
            "missing or malformed bearer token",
        ));
    }
    let review = TokenReview {
        spec: TokenReviewSpec {
            token: Some(token.to_string()),
            audiences: Some(vec![audience.to_string()]),
        },
        ..Default::default()
    };
    let reviewed = tokio::time::timeout(
        Duration::from_secs(10),
        Api::<TokenReview>::all(client.clone()).create(&PostParams::default(), &review),
    )
    .await
    .map_err(|_| AccessError::Unavailable)?
    .map_err(|_| AccessError::Unavailable)?;
    let status = reviewed
        .status
        .ok_or(AccessError::Authentication("no decision"))?;
    if status.authenticated != Some(true)
        || status.error.is_some()
        || !status
            .audiences
            .as_ref()
            .is_some_and(|audiences| audiences.iter().any(|value| value == audience))
    {
        return Err(AccessError::Authentication("invalid token or audience"));
    }
    let user = status.user.ok_or(AccessError::Authentication("no user"))?;
    let name = user
        .username
        .filter(|name| !name.is_empty() && name != "system:anonymous")
        .ok_or(AccessError::Authentication("anonymous user"))?;
    Ok(Subject {
        user: name,
        uid: user.uid,
        groups: user.groups.unwrap_or_default(),
        extra: user.extra,
    })
}

pub fn bearer(header: Option<&str>) -> Result<&str, AccessError> {
    header
        .and_then(|header| header.strip_prefix("Bearer "))
        .filter(|token| {
            !token.is_empty() && token.len() <= 16384 && !token.chars().any(char::is_whitespace)
        })
        .ok_or(AccessError::Authentication("bearer token required"))
}

pub async fn require(
    client: &kube::Client,
    subject: &Subject,
    attributes: ResourceAttributes,
) -> Result<(), AccessError> {
    let review = SubjectAccessReview {
        spec: SubjectAccessReviewSpec {
            user: Some(subject.user.clone()),
            uid: subject.uid.clone(),
            groups: Some(subject.groups.clone()),
            extra: subject.extra.clone(),
            resource_attributes: Some(attributes),
            ..Default::default()
        },
        ..Default::default()
    };
    let answer = tokio::time::timeout(
        Duration::from_secs(10),
        Api::<SubjectAccessReview>::all(client.clone()).create(&PostParams::default(), &review),
    )
    .await
    .map_err(|_| AccessError::Unavailable)?
    .map_err(|_| AccessError::Unavailable)?;
    match verdict(answer.status) {
        Verdict::Allowed => Ok(()),
        Verdict::Denied(_) => Err(AccessError::Forbidden),
    }
}

pub fn permission(
    namespace: &str,
    resource: &str,
    subresource: Option<&str>,
    name: Option<&str>,
    verb: &str,
) -> ResourceAttributes {
    ResourceAttributes {
        group: Some(GROUP.to_string()),
        namespace: Some(namespace.to_string()),
        resource: Some(resource.to_string()),
        subresource: subresource.map(str::to_string),
        name: name.map(str::to_string),
        verb: Some(verb.to_string()),
        ..Default::default()
    }
}

#[cfg(test)]
mod tests {
    use k8s_openapi::api::authorization::v1::{ResourceAttributes, SubjectAccessReviewStatus};

    use crate::access::{Subject, Verdict, review, verdict};
    use crate::store::RevisionKey;

    #[test]
    fn a_revision_is_reviewed_as_a_namespaced_checkpoint_named_after_its_workload() {
        let subject = Subject::service_account("serving", "qwen");
        assert_eq!(subject.user, "system:serviceaccount:serving:qwen");
        assert_eq!(
            subject.groups,
            [
                "system:serviceaccounts",
                "system:serviceaccounts:serving",
                "system:authenticated"
            ]
        );
        let revision: RevisionKey = "serving/qwen3-8b@prefill+0/7b9f694bf8".parse().unwrap();
        let spec = review(&subject, &revision).spec;
        assert_eq!(spec.user.as_deref(), Some(subject.user.as_str()));
        assert_eq!(spec.groups.as_ref(), Some(&subject.groups));
        assert_eq!(spec.non_resource_attributes, None);
        assert_eq!(
            spec.resource_attributes,
            Some(ResourceAttributes {
                group: Some("snapshot.llm-d.ai".to_string()),
                resource: Some("checkpoints".to_string()),
                verb: Some("get".to_string()),
                namespace: Some("serving".to_string()),
                name: Some("qwen3-8b".to_string()),
                ..Default::default()
            })
        );
    }

    #[test]
    fn only_an_explicit_allow_is_allowed() {
        let status = |allowed, denied, reason: &str, error: &str| {
            Some(SubjectAccessReviewStatus {
                allowed,
                denied,
                reason: Some(reason.to_string()),
                evaluation_error: Some(error.to_string()),
            })
        };
        let denied = |why: &str| Verdict::Denied(why.to_string());
        let cases = [
            (status(true, None, "", ""), Verdict::Allowed),
            (status(true, Some(false), "bound", ""), Verdict::Allowed),
            (
                status(true, Some(true), "contradiction", ""),
                denied("contradiction"),
            ),
            (
                status(false, None, "", ""),
                denied("no RBAC rule grants get on checkpoints.snapshot.llm-d.ai"),
            ),
            (
                status(false, Some(true), "forbidden by webhook", ""),
                denied("forbidden by webhook"),
            ),
            (
                status(false, None, "", "role not found"),
                denied("role not found"),
            ),
            (
                status(false, None, "no binding", "role not found"),
                denied("no binding; role not found"),
            ),
            (None, denied("the API server returned no decision")),
        ];
        for (number, (status, wanted)) in cases.into_iter().enumerate() {
            assert_eq!(verdict(status), wanted, "case {number}");
        }
    }
    #[tokio::test]
    async fn token_review_binds_audience_and_preserves_the_authenticated_principal() {
        use http_body_util::{BodyExt, Full};
        use hyper::{Request, Response, body::Bytes};
        use serde_json::json;
        for (authenticated, audience, allowed, unavailable) in [
            (true, "snapshotd-peers", true, false),
            (false, "snapshotd-peers", true, false),
            (true, "kubernetes", true, false),
            (true, "snapshotd-peers", false, false),
            (true, "snapshotd-peers", true, true),
        ] {
            let service = tower::service_fn(
                move |request: Request<kube::client::Body>| async move {
                    if unavailable {
                        return Err(std::io::Error::other("API unavailable"));
                    }
                    let path = request.uri().path().to_string();
                    let body = request.into_body().collect().await.unwrap().to_bytes();
                    let input: serde_json::Value = serde_json::from_slice(&body).unwrap();
                    let output = if path.ends_with("/tokenreviews") {
                        assert_eq!(input["spec"]["audiences"], json!(["snapshotd-peers"]));
                        assert_eq!(input["spec"]["token"], "a-token");
                        json!({"apiVersion":"authentication.k8s.io/v1","kind":"TokenReview","spec":{},"status":{
                            "authenticated":authenticated,"audiences":[audience],
                            "user":{"username":"peer-sa","uid":"sa-uid","groups":["authenticated"],"extra":{"credential":["bound-pod"]}}
                        }})
                    } else {
                        assert!(path.ends_with("/subjectaccessreviews"));
                        let spec = &input["spec"];
                        assert_eq!(spec["user"], "peer-sa");
                        assert_eq!(spec["uid"], "sa-uid");
                        assert_eq!(spec["extra"]["credential"], json!(["bound-pod"]));
                        assert_eq!(
                            spec["resourceAttributes"],
                            json!({"group":"snapshot.llm-d.ai","namespace":"tenant-a","resource":"checkpoints","subresource":"transfer","name":"model","verb":"get"})
                        );
                        json!({"apiVersion":"authorization.k8s.io/v1","kind":"SubjectAccessReview","spec":{},"status":{"allowed":allowed}})
                    };
                    Ok::<_, std::io::Error>(Response::new(Full::new(Bytes::from(
                        serde_json::to_vec(&output).unwrap(),
                    ))))
                },
            );
            let client = kube::Client::new(service, "default");
            let result = async {
                let subject = super::authenticate(&client, "a-token", "snapshotd-peers").await?;
                super::require(
                    &client,
                    &subject,
                    super::permission(
                        "tenant-a",
                        "checkpoints",
                        Some("transfer"),
                        Some("model"),
                        "get",
                    ),
                )
                .await
            }
            .await;
            assert_eq!(
                result.is_ok(),
                authenticated && audience == "snapshotd-peers" && allowed && !unavailable
            );
        }
    }

    #[test]
    fn bearer_headers_and_ambiguous_decisions_fail_closed() {
        for value in [
            None,
            Some("Basic abc"),
            Some("Bearer "),
            Some("Bearer one two"),
            Some("Bearer token\n"),
        ] {
            assert!(super::bearer(value).is_err());
        }
        assert_eq!(super::bearer(Some("Bearer token")).unwrap(), "token");
        assert!(matches!(
            verdict(Some(SubjectAccessReviewStatus {
                allowed: true,
                evaluation_error: Some("webhook unavailable".into()),
                ..Default::default()
            })),
            Verdict::Denied(_)
        ));
    }
}
