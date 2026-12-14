use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::{Context, Result, ensure};
use tokio::io::{AsyncReadExt, AsyncWriteExt, BufStream};
use tokio::net::UnixStream;
use tokio::time::{Instant, sleep};
use tracing::warn;

use crate::node::process::{HostPid, PodPid};
use snapshotd_shim::{Phase, Reply, Request, SOCKET};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Progress {
    pub started: bool,
    pub serving: bool,
    pub phase: Phase,
}

#[derive(Debug, thiserror::Error)]
pub enum ShimError {
    #[error("the shim refused {request:?}: {reason}")]
    Refused { request: Request, reason: String },
    #[error("unexpected {reply:?}")]
    Unexpected { reply: Reply },
    #[error("{} is served by process {peer:?}, not the container's init {expected}", socket.display())]
    NotTheShim {
        socket: PathBuf,
        expected: HostPid,
        peer: Option<i32>,
    },
}

pub struct ShimClient {
    stream: BufStream<UnixStream>,
    usable: bool,
    rpc_timeout: Duration,
}

impl ShimClient {
    pub async fn connect(init: HostPid, within: Duration) -> Result<Self> {
        Self::connect_at(&init.root(SOCKET), init, within).await
    }

    async fn connect_at(socket: &Path, init: HostPid, within: Duration) -> Result<Self> {
        let deadline = Instant::now() + within;
        let stream = loop {
            match UnixStream::connect(socket).await {
                Ok(stream) => break stream,
                Err(error) if Instant::now() >= deadline => {
                    return Err(error).with_context(|| format!("connect {}", socket.display()));
                }
                Err(_) => sleep(Duration::from_millis(200)).await,
            }
        };
        let peer = stream
            .peer_cred()
            .with_context(|| format!("read the peer of {}", socket.display()))?
            .pid();
        if peer != Some(init.0) {
            warn!(
                security = "shim-impostor",
                socket = %socket.display(),
                expected = %init,
                peer = ?peer,
                "a process other than the container's init serves the shim's socket"
            );
            return Err(ShimError::NotTheShim {
                socket: socket.to_path_buf(),
                expected: init,
                peer,
            }
            .into());
        }
        Ok(Self {
            stream: BufStream::new(stream),
            usable: true,
            rpc_timeout: Duration::from_secs(10),
        })
    }

    async fn call(&mut self, request: Request) -> Result<Reply> {
        ensure!(
            self.usable,
            "the shim connection failed during an earlier request"
        );
        let result = tokio::time::timeout(self.rpc_timeout, self.exchange(request))
            .await
            .context("shim RPC timed out")
            .and_then(|result| result);
        if result.is_err() {
            self.usable = false;
        }
        result
    }

    async fn exchange(&mut self, request: Request) -> Result<Reply> {
        let mut line = serde_json::to_vec(&request)?;
        line.push(b'\n');
        self.stream.write_all(&line).await?;
        self.stream.flush().await?;
        let mut answer = Vec::new();
        loop {
            let byte = self
                .stream
                .read_u8()
                .await
                .context("read the shim's reply")?;
            if byte == b'\n' {
                break;
            }
            ensure!(answer.len() < 8192, "oversized shim reply");
            answer.push(byte);
        }
        match serde_json::from_slice(&answer).context("parse the shim's reply")? {
            Reply::Refused { reason } => Err(ShimError::Refused { request, reason }.into()),
            reply => Ok(reply),
        }
    }

    async fn done(&mut self, request: Request) -> Result<()> {
        match self.call(request).await? {
            Reply::Done => Ok(()),
            reply => Err(ShimError::Unexpected { reply }.into()),
        }
    }

    pub async fn progress(&mut self) -> Result<Progress> {
        match self.call(Request::State).await? {
            Reply::State {
                started,
                serving,
                phase,
            } => Ok(Progress {
                started,
                serving,
                phase,
            }),
            reply => Err(ShimError::Unexpected { reply }.into()),
        }
    }

    pub async fn begin(&mut self, lease_seconds: u64) -> Result<()> {
        self.done(Request::Begin { lease_seconds }).await
    }

    pub async fn start(&mut self) -> Result<PodPid> {
        match self.call(Request::Start).await? {
            Reply::Started { pid } => Ok(PodPid(pid)),
            reply => Err(ShimError::Unexpected { reply }.into()),
        }
    }

    pub async fn release(&mut self) -> Result<()> {
        self.done(Request::Release).await
    }

    pub async fn adopt(&mut self, pid: PodPid) -> Result<()> {
        self.done(Request::Adopt { pid: pid.0 }).await
    }

    pub async fn serving(&mut self) -> Result<()> {
        self.done(Request::Serving).await
    }

    pub async fn fail(&mut self) -> Result<()> {
        self.done(Request::Fail).await
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use tokio::net::UnixListener;

    use crate::node::process::HostPid;
    use crate::node::shim::{ShimClient, ShimError};

    fn socket(name: &str) -> std::path::PathBuf {
        let path =
            std::env::temp_dir().join(format!("snapshotd-shim-{name}-{}.sock", std::process::id()));
        let _ = std::fs::remove_file(&path);
        path
    }

    #[tokio::test]
    async fn the_shim_is_the_process_it_was_expected_to_be() {
        let path = socket("ours");
        let _listener = UnixListener::bind(&path).unwrap();
        let ours = HostPid(i32::try_from(std::process::id()).unwrap());
        ShimClient::connect_at(&path, ours, Duration::from_secs(1))
            .await
            .unwrap();
        std::fs::remove_file(&path).unwrap();
    }

    #[tokio::test]
    async fn a_socket_served_by_another_process_is_refused() {
        let path = socket("impostor");
        let _listener = UnixListener::bind(&path).unwrap();
        let ours = i32::try_from(std::process::id()).unwrap();
        let error = match ShimClient::connect_at(&path, HostPid(1), Duration::from_secs(1)).await {
            Ok(_) => panic!("connected to a socket process {ours} serves"),
            Err(error) => error,
        };
        match error.downcast_ref::<ShimError>() {
            Some(ShimError::NotTheShim { expected, peer, .. }) => {
                assert_eq!(*expected, HostPid(1));
                assert_eq!(*peer, Some(ours));
            }
            other => panic!("{other:?}"),
        }
        std::fs::remove_file(&path).unwrap();
    }

    #[tokio::test]
    async fn no_shim_within_the_time_allowed_is_an_error() {
        let path = socket("absent");
        assert!(
            ShimClient::connect_at(&path, HostPid(1), Duration::from_millis(300))
                .await
                .is_err()
        );
    }
    #[tokio::test]
    async fn an_unresponsive_shim_times_out_and_cannot_desynchronize_the_next_call() {
        let path = socket("stalled");
        let listener = UnixListener::bind(&path).unwrap();
        let ours = HostPid(std::process::id() as i32);
        let mut client = ShimClient::connect_at(&path, ours, Duration::from_secs(1))
            .await
            .unwrap();
        client.rpc_timeout = Duration::from_millis(50);
        let (_server, _) = listener.accept().await.unwrap();
        let error = client.progress().await.unwrap_err();
        assert!(format!("{error:#}").contains("timed out"));
        let error = client.progress().await.unwrap_err();
        assert!(format!("{error:#}").contains("earlier request"));
        std::fs::remove_file(path).unwrap();
    }
}
