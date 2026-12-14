//! PID 1 of a workload container. It starts the server when the node daemon
//! says to, or stays out of the way while the daemon restores a checkpoint
//! into this pod, and then looks after whichever server it ends up with.
//!
//! ```text
//! node daemon ──(shim.sock, through /proc/<pid>/root)──► shim (PID 1)
//!   Start            spawn the server in its own session
//!   Release          the server is about to be checkpointed; its exit is expected
//!   Adopt { pid }    the server is now this restored process
//!   Serving          open the readiness port
//!   State            what has happened so far, for a daemon that restarted
//!   Fail             exit, so the container starts over
//! ```
//!
//! Only the node daemon may talk to the shim, and only one connection at a
//! time. The daemon runs in the node's PID namespace, so the kernel reports
//! its PID to the shim as 0; every process of the container has a PID here,
//! and its connections are closed unanswered.
use std::fs::{self, File, OpenOptions};
use std::io::{self, ErrorKind, Read, Seek, SeekFrom, Write};
use std::net::{Ipv4Addr, SocketAddr, TcpListener, TcpStream};
use std::os::fd::AsRawFd;
use std::os::unix::net::{UnixListener, UnixStream};
use std::os::unix::process::CommandExt;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use clap::Parser;
use rustix::process::{Pid, Signal, WaitOptions};
use snapshotd_shim::{Phase, Reply, Request, SERVER_LOG, SOCKET};

const MAX_REQUEST: usize = 8192;
const TICK: Duration = Duration::from_millis(100);
const PROBE: Duration = Duration::from_millis(200);
const READY: &[u8] = b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";

#[derive(Debug, thiserror::Error)]
enum ShimError {
    #[error("the server was already started")]
    AlreadyStarted,
    #[error("{pid} is not a process ID")]
    NotAPid { pid: i32 },
    #[error("the server is running; only a released or unstarted one is replaced")]
    StillRunning,
    #[error("process {pid} is gone")]
    Gone { pid: i32 },
    #[error("process {pid} is a child of {parent}, not of the shim")]
    NotAChild { pid: i32, parent: i32 },
    #[error("process {pid} is in session {session}; a server leads its own")]
    NotASessionLeader { pid: i32, session: i32 },
}

/// What `/proc/<pid>/stat` says about a process's parent and session.
#[derive(Debug, PartialEq, Eq)]
struct Lineage {
    parent: i32,
    session: i32,
}

impl Lineage {
    /// The fields after the command name, which may itself hold spaces and
    /// parentheses: state, parent, process group, session.
    fn parse(stat: &str) -> Option<Self> {
        let (_, rest) = stat.rsplit_once(") ")?;
        let mut fields = rest.split(' ');
        let parent = fields.nth(1)?.parse().ok()?;
        let session = fields.nth(1)?.parse().ok()?;
        Some(Self { parent, session })
    }

    fn of(pid: i32) -> Option<Self> {
        Self::parse(&fs::read_to_string(format!("/proc/{pid}/stat")).ok()?)
    }
}

/// The PID of the process at the other end of `stream`, in this process's
/// PID namespace; 0 for one outside it.
fn peer_pid(stream: &UnixStream) -> io::Result<i32> {
    let mut credentials = libc::ucred {
        pid: 0,
        uid: 0,
        gid: 0,
    };
    let mut length = std::mem::size_of::<libc::ucred>() as libc::socklen_t;
    // SAFETY: the buffer is a ucred, its length is given, and both live
    // across the call.
    let status = unsafe {
        libc::getsockopt(
            stream.as_raw_fd(),
            libc::SOL_SOCKET,
            libc::SO_PEERCRED,
            (&raw mut credentials).cast(),
            &mut length,
        )
    };
    if status != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(credentials.pid)
}

#[derive(Parser)]
#[command(name = "snapshotd-shim")]
struct Args {
    /// Where the node daemon connects.
    #[arg(long, default_value = SOCKET)]
    socket: PathBuf,
    /// Where the server's output goes; it is copied to this process's output.
    #[arg(long, default_value = SERVER_LOG)]
    log: PathBuf,
    /// Port opened once the server answers requests. It accepts connections
    /// and answers any HTTP request with 200, for a TCP or an HTTP probe.
    #[arg(long, default_value_t = 8001)]
    ready_port: u16,
    /// Port the server listens on; used only when no node daemon shows up.
    #[arg(long, default_value_t = 8000)]
    port: u16,
    /// Seconds to wait for the node daemon before starting the server without it.
    #[arg(long, default_value_t = 30)]
    daemon_wait_s: u64,
    /// Answer processes of this PID namespace as the node daemon, which only
    /// a test that plays the daemon wants.
    #[arg(long, hide = true)]
    trust_local_peers: bool,
    /// Seconds allowed for graceful termination before killing the server group.
    #[arg(long, default_value_t = 10)]
    shutdown_timeout_s: u64,
    /// The server's command line.
    #[arg(last = true, required = true)]
    command: Vec<String>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Server {
    NotStarted,
    Running(Pid),
    /// Stopped for a checkpoint; a restored one follows.
    Released(Option<Pid>),
}

struct Daemon {
    stream: UnixStream,
    unread: Vec<u8>,
}

struct Shim {
    args: Args,
    listener: UnixListener,
    daemon: Option<Daemon>,
    daemon_seen: bool,
    disconnected: Option<Instant>,
    operation_deadline: Option<Instant>,
    server: Server,
    ready: Option<TcpListener>,
    log: Option<File>,
    began: Instant,
    failed: bool,
}

fn termination_signals() -> libc::sigset_t {
    // SAFETY: sigemptyset and sigaddset initialize and edit a set this
    // function owns.
    unsafe {
        let mut set = std::mem::zeroed();
        libc::sigemptyset(&mut set);
        libc::sigaddset(&mut set, libc::SIGTERM);
        libc::sigaddset(&mut set, libc::SIGINT);
        set
    }
}

fn terminated_within(tick: Duration) -> bool {
    let timeout = libc::timespec {
        tv_sec: tick.as_secs() as _,
        tv_nsec: tick.subsec_nanos() as libc::c_long,
    };
    // SAFETY: the set and the timeout live across the call, and a null info
    // pointer is allowed.
    unsafe { libc::sigtimedwait(&termination_signals(), std::ptr::null_mut(), &timeout) > 0 }
}

impl Shim {
    fn new(args: Args) -> Result<Self> {
        for path in [&args.socket, &args.log] {
            if let Some(directory) = path.parent() {
                fs::create_dir_all(directory)
                    .with_context(|| format!("create {}", directory.display()))?;
            }
        }
        match fs::remove_file(&args.socket) {
            Err(error) if error.kind() != ErrorKind::NotFound => {
                return Err(error).context("remove a stale socket");
            }
            _ => {}
        }
        let listener = UnixListener::bind(&args.socket)
            .with_context(|| format!("listen on {}", args.socket.display()))?;
        listener.set_nonblocking(true)?;
        Ok(Self {
            args,
            listener,
            daemon: None,
            daemon_seen: false,
            disconnected: None,
            operation_deadline: None,
            server: Server::NotStarted,
            ready: None,
            log: None,
            began: Instant::now(),
            failed: false,
        })
    }

    fn start(&mut self) -> Result<Pid> {
        if self.server != Server::NotStarted {
            return Err(ShimError::AlreadyStarted.into());
        }
        let log = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.args.log)
            .with_context(|| format!("open {}", self.args.log.display()))?;
        let mut command = Command::new(&self.args.command[0]);
        command
            .args(&self.args.command[1..])
            .stdin(Stdio::null())
            .stdout(log.try_clone()?)
            .stderr(log);
        // SAFETY: setsid and sigprocmask are async-signal-safe and act only
        // on the child between fork and exec.
        unsafe {
            command.pre_exec(|| {
                rustix::process::setsid()?;
                if libc::sigprocmask(
                    libc::SIG_UNBLOCK,
                    &termination_signals(),
                    std::ptr::null_mut(),
                ) != 0
                {
                    return Err(std::io::Error::last_os_error());
                }
                Ok(())
            });
        }
        let child = command
            .spawn()
            .with_context(|| format!("start {:?}", self.args.command))?;
        let pid = Pid::from_child(&child);
        self.server = Server::Running(pid);
        println!("shim: started the server as process {}", child.id());
        Ok(pid)
    }

    fn handle(&mut self, request: Request) -> Reply {
        let outcome = match request {
            Request::Begin { lease_seconds } => {
                if lease_seconds == 0
                    || lease_seconds > 86400
                    || self.operation_deadline.is_some()
                    || self.ready.is_some()
                {
                    Ok(Reply::Refused {
                        reason: "invalid or already active operation lease".to_string(),
                    })
                } else {
                    self.operation_deadline =
                        Some(Instant::now() + Duration::from_secs(lease_seconds));
                    Ok(Reply::Done)
                }
            }
            Request::Start => self.start().map(|pid| Reply::Started {
                pid: pid.as_raw_nonzero().get(),
            }),
            Request::Release => {
                let Server::Running(pid) = self.server else {
                    return Reply::Refused {
                        reason: "only a running server can be released".to_string(),
                    };
                };
                self.ready = None;
                self.server = Server::Released(Some(pid));
                Ok(Reply::Done)
            }
            Request::Adopt { pid } => match self.adoptable(pid) {
                Ok(pid) => {
                    self.server = Server::Running(pid);
                    Ok(Reply::Done)
                }
                Err(error) => Err(error.into()),
            },
            Request::Serving => self.serve().map(|()| Reply::Done),
            Request::State => Ok(Reply::State {
                started: self.server != Server::NotStarted,
                serving: self.ready.is_some(),
                phase: self.phase(),
            }),
            Request::Fail => {
                self.failed = true;
                Ok(Reply::Done)
            }
        };
        outcome.unwrap_or_else(|error| Reply::Refused {
            reason: format!("{error:#}"),
        })
    }

    fn phase(&self) -> Phase {
        if self.ready.is_some() {
            return Phase::Serving;
        }
        if matches!(self.server, Server::Released(_)) {
            return Phase::Released;
        }
        if self.operation_deadline.is_some() {
            return Phase::Operating;
        }
        match self.server {
            Server::NotStarted => Phase::Waiting,
            Server::Running(_) => Phase::Running,
            Server::Released(_) => Phase::Released,
        }
    }

    /// A restored server: a child of the shim that leads its own session,
    /// replacing a server that was released or never started.
    fn adoptable(&self, raw: i32) -> Result<Pid, ShimError> {
        if matches!(self.server, Server::Running(_)) {
            return Err(ShimError::StillRunning);
        }
        let pid = Pid::from_raw(raw).ok_or(ShimError::NotAPid { pid: raw })?;
        let lineage = Lineage::of(raw).ok_or(ShimError::Gone { pid: raw })?;
        let shim = rustix::process::getpid().as_raw_nonzero().get();
        if lineage.parent != shim {
            return Err(ShimError::NotAChild {
                pid: raw,
                parent: lineage.parent,
            });
        }
        if lineage.session != raw {
            return Err(ShimError::NotASessionLeader {
                pid: raw,
                session: lineage.session,
            });
        }
        Ok(pid)
    }

    /// Take `stream` as the daemon's connection if it is the daemon's and no
    /// other is open; otherwise close it.
    fn admit(&mut self, stream: UnixStream) -> Result<()> {
        self.hear_daemon()?;
        if self.daemon.is_some() {
            println!("shim: refused a connection while the node daemon's is open");
            return Ok(());
        }
        match peer_pid(&stream) {
            Ok(0) => {}
            Ok(_) if self.args.trust_local_peers => {}
            Ok(pid) => {
                println!("shim: refused a connection from process {pid} of this container");
                return Ok(());
            }
            Err(error) => {
                println!("shim: refused a connection whose peer is unknown: {error}");
                return Ok(());
            }
        }
        stream.set_nonblocking(true)?;
        self.daemon = Some(Daemon {
            stream,
            unread: Vec::new(),
        });
        self.daemon_seen = true;
        self.disconnected = None;
        Ok(())
    }

    fn serve(&mut self) -> Result<()> {
        if !matches!(self.server, Server::Running(_)) {
            return Err(ShimError::StillRunning.into());
        }
        if self.ready.is_none() {
            let address = SocketAddr::from((Ipv4Addr::UNSPECIFIED, self.args.ready_port));
            let ready = TcpListener::bind(address)
                .with_context(|| format!("open the readiness port {address}"))?;
            ready.set_nonblocking(true)?;
            self.ready = Some(ready);
            self.operation_deadline = None;
            println!("shim: serving");
        }
        Ok(())
    }

    /// Answer the daemon, then take a new connection if that one closed.
    fn talk_to_daemon(&mut self) -> Result<()> {
        self.hear_daemon()?;
        for _ in 0..16 {
            match self.listener.accept() {
                Ok((stream, _)) => self.admit(stream)?,
                Err(error) if error.kind() == ErrorKind::WouldBlock => break,
                Err(error) => return Err(error).context("accept the node daemon"),
            }
        }
        self.hear_daemon()
    }

    fn hear_daemon(&mut self) -> Result<()> {
        let Some(mut daemon) = self.daemon.take() else {
            return Ok(());
        };
        let mut chunk = [0; 4096];
        let open = loop {
            match daemon.stream.read(&mut chunk) {
                Ok(0) => break false,
                Ok(read) => {
                    daemon.unread.extend_from_slice(&chunk[..read]);
                    if daemon.unread.len() > MAX_REQUEST {
                        println!("shim: refused oversized daemon input");
                        return Ok(());
                    }
                }
                Err(error) if error.kind() == ErrorKind::WouldBlock => break true,
                Err(error) if error.kind() == ErrorKind::Interrupted => {}
                Err(_) => break false,
            }
        };
        while let Some(end) = daemon.unread.iter().position(|&byte| byte == b'\n') {
            let line: Vec<u8> = daemon.unread.drain(..=end).collect();
            let reply = match serde_json::from_slice::<Request>(&line) {
                Ok(request) => self.handle(request),
                Err(error) => Reply::Refused {
                    reason: format!("unreadable request: {error}"),
                },
            };
            let mut line = serde_json::to_vec(&reply)?;
            line.push(b'\n');
            daemon.stream.set_nonblocking(false)?;
            daemon.stream.set_write_timeout(Some(PROBE))?;
            let written = daemon.stream.write_all(&line);
            daemon.stream.set_nonblocking(true)?;
            if written.is_err() {
                return Ok(());
            }
        }
        if open {
            self.daemon = Some(daemon);
        }
        Ok(())
    }

    /// Reap every exited child. Returns the server's exit code if it was the
    /// server and it was not released.
    fn reap(&mut self) -> Result<Option<i32>> {
        loop {
            match rustix::process::wait(WaitOptions::NOHANG) {
                Ok(Some((pid, status))) => {
                    if self.server == Server::Released(Some(pid)) {
                        self.server = Server::Released(None);
                    }
                    if self.server == Server::Running(pid) {
                        let code = status
                            .exit_status()
                            .or_else(|| status.terminating_signal().map(|signal| 128 + signal))
                            .unwrap_or(1);
                        return Ok(Some(code));
                    }
                }
                Ok(None) => return Ok(None),
                Err(rustix::io::Errno::CHILD) => return Ok(None),
                Err(rustix::io::Errno::INTR) => {}
                Err(error) => return Err(error).context("reap children"),
            }
        }
    }

    fn without_a_daemon(&mut self) -> Result<()> {
        if self.ready.is_some() {
            return Ok(());
        }
        if self
            .operation_deadline
            .is_some_and(|deadline| Instant::now() >= deadline)
        {
            println!("shim: operation lease expired; restarting the container");
            self.failed = true;
            return Ok(());
        }
        if self.daemon_seen {
            if self.daemon.is_some() {
                self.disconnected = None;
                return Ok(());
            }
            let since = *self.disconnected.get_or_insert_with(Instant::now);
            if since.elapsed() < Duration::from_secs(self.args.daemon_wait_s) {
                return Ok(());
            }
            if self.server != Server::NotStarted || self.operation_deadline.is_some() {
                println!("shim: node daemon disappeared during startup; restarting the container");
                self.failed = true;
                return Ok(());
            }
            self.daemon_seen = false;
        }
        if self.server == Server::NotStarted
            && self.began.elapsed() >= Duration::from_secs(self.args.daemon_wait_s)
        {
            println!("shim: no node daemon, starting the server without it");
            self.start()?;
        }
        if matches!(self.server, Server::Running(_)) && self.ready.is_none() {
            let server = SocketAddr::from((Ipv4Addr::LOCALHOST, self.args.port));
            if TcpStream::connect_timeout(&server, TICK).is_ok() {
                self.serve()?;
            }
        }
        Ok(())
    }

    fn answer_probes(&self) {
        let Some(ready) = &self.ready else { return };
        for _ in 0..16 {
            let Ok((mut probe, _)) = ready.accept() else {
                break;
            };
            let _ = probe.set_nonblocking(false);
            let _ = probe.set_read_timeout(Some(PROBE));
            let _ = probe.set_write_timeout(Some(PROBE));
            let _ = probe.read(&mut [0; 1024]);
            let _ = probe.write_all(READY);
        }
    }

    fn copy_log(&mut self) -> Result<()> {
        if self.log.is_none() {
            match File::open(&self.args.log) {
                Ok(log) => self.log = Some(log),
                Err(error) if error.kind() == ErrorKind::NotFound => return Ok(()),
                Err(error) => return Err(error).context("open the server's log"),
            }
        }
        let Some(log) = &mut self.log else {
            return Ok(());
        };
        let position = log.stream_position()?;
        if log.metadata()?.len() < position {
            log.seek(SeekFrom::Start(0))?;
        }
        std::io::copy(&mut log.take(64 * 1024), &mut std::io::stdout().lock())
            .context("copy the server's log")?;
        Ok(())
    }

    fn stop_server(&self) {
        if let Server::Running(pid) | Server::Released(Some(pid)) = self.server {
            let _ = rustix::process::kill_process_group(pid, Signal::TERM);
        }
    }

    fn run(mut self) -> Result<i32> {
        let mut stopping = false;
        let mut stop_deadline = None;
        loop {
            if terminated_within(TICK) && !stopping {
                println!("shim: terminating");
                stopping = true;
                stop_deadline =
                    Some(Instant::now() + Duration::from_secs(self.args.shutdown_timeout_s));
                self.stop_server();
                if !matches!(self.server, Server::Running(_)) {
                    return Ok(0);
                }
            }
            if stop_deadline.is_some_and(|deadline| Instant::now() >= deadline) {
                if let Server::Running(pid) | Server::Released(Some(pid)) = self.server {
                    let _ = rustix::process::kill_process_group(pid, Signal::KILL);
                }
                return Ok(0);
            }
            if !stopping {
                self.talk_to_daemon()?;
            }
            let exited = self.reap()?;
            self.copy_log()?;
            if self.failed {
                println!("shim: the node daemon gave up on this container");
                self.stop_server();
                return Ok(1);
            }
            if let Some(code) = exited {
                println!("shim: the server exited with {code}");
                return Ok(if stopping { 0 } else { code });
            }
            self.without_a_daemon()?;
            self.answer_probes();
        }
    }
}

fn run(args: Args) -> Result<i32> {
    // SAFETY: blocking signals for this thread before any other exists; the
    // set lives across the call.
    if unsafe {
        libc::sigprocmask(
            libc::SIG_BLOCK,
            &termination_signals(),
            std::ptr::null_mut(),
        )
    } != 0
    {
        return Err(std::io::Error::last_os_error()).context("block termination signals");
    }
    rustix::process::set_child_subreaper(rustix::process::getpid().into())
        .context("become the reaper of restored processes")?;
    Shim::new(args)?.run()
}

fn main() -> Result<()> {
    std::process::exit(run(Args::parse())?)
}
