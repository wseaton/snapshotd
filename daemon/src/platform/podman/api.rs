//! Read-only Podman native API over a local, root-owned Unix service.
use std::path::PathBuf;
use std::time::Duration;

use anyhow::{Context, Result, ensure};
use http_body_util::{BodyExt, Empty, Limited};
use hyper::{Request, body::Bytes, client::conn::http1};
use hyper_util::rt::TokioIo;
use serde::de::DeserializeOwned;
use tokio::net::UnixStream;

#[derive(Clone)]
pub struct Api(pub PathBuf);

impl Api {
    pub async fn get<T: DeserializeOwned>(&self, path: &str) -> Result<T> {
        tokio::time::timeout(Duration::from_secs(10), async {
            let stream = UnixStream::connect(&self.0)
                .await
                .context("connect to Podman Unix socket")?;
            let peer = stream.peer_cred()?;
            ensure!(
                peer.uid() == 0 && peer.pid().is_some_and(|pid| pid > 0),
                "Podman must be rootful and its host PID namespace visible to snapshotd"
            );
            let (mut sender, connection) = http1::handshake(TokioIo::new(stream)).await?;
            let connection = tokio::spawn(async move {
                let _ = connection.await;
            });
            // Abort the connection on cancellation/timeout as well as normal completion.
            let _connection = Connection(connection);
            let request = Request::builder()
                .uri(format!("/v5.0.0/libpod/{path}"))
                .header("Host", "localhost")
                .body(Empty::<Bytes>::new())?;
            let response = sender
                .send_request(request)
                .await
                .context("Podman API request")?;
            ensure!(
                response.status().is_success(),
                "Podman API returned {}",
                response.status()
            );
            let bytes = Limited::new(response.into_body(), 8 * 1024 * 1024)
                .collect()
                .await
                .map_err(|_| anyhow::anyhow!("Podman response unreadable or exceeds 8 MiB"))?
                .to_bytes();
            serde_json::from_slice(&bytes).context("decode Podman API response")
        })
        .await
        .context("Podman API request timed out")?
    }
}

struct Connection(tokio::task::JoinHandle<()>);
impl Drop for Connection {
    fn drop(&mut self) {
        self.0.abort();
    }
}
