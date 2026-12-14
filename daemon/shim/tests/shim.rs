//! The shim, run as the real binary: a test stands in for the node daemon on
//! its socket, and the servers are real processes.
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

struct Shim {
    child: Child,
    dir: PathBuf,
    ready_port: u16,
}

fn free_port() -> u16 {
    TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port()
}

fn wait_until(what: &str, mut done: impl FnMut() -> bool) {
    let deadline = Instant::now() + Duration::from_secs(20);
    while !done() {
        assert!(Instant::now() < deadline, "timed out waiting for {what}");
        std::thread::sleep(Duration::from_millis(50));
    }
}

impl Shim {
    /// A shim that answers this test as its node daemon.
    fn start(name: &str, extra: &[&str], command: &[&str]) -> Self {
        let mut trusting = vec!["--trust-local-peers"];
        trusting.extend_from_slice(extra);
        Self::start_as(name, &trusting, command)
    }

    /// A shim that answers only a daemon outside this PID namespace, as in a
    /// pod.
    fn start_as(name: &str, extra: &[&str], command: &[&str]) -> Self {
        let dir =
            std::env::temp_dir().join(format!("snapshotd-shim-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let ready_port = free_port();
        let child = Command::new(env!("CARGO_BIN_EXE_snapshotd-shim"))
            .arg("--socket")
            .arg(dir.join("shim.sock"))
            .arg("--log")
            .arg(dir.join("server.log"))
            .args(["--ready-port", &ready_port.to_string()])
            .args(extra)
            .arg("--")
            .args(command)
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        let shim = Self {
            child,
            dir,
            ready_port,
        };
        wait_until("the shim's socket", || shim.dir.join("shim.sock").exists());
        shim
    }

    fn connect(&self) -> UnixStream {
        let mut stream = None;
        wait_until("the shim listener", || {
            match UnixStream::connect(self.dir.join("shim.sock")) {
                Ok(connected) => {
                    stream = Some(connected);
                    true
                }
                Err(error)
                    if matches!(
                        error.kind(),
                        std::io::ErrorKind::ConnectionRefused | std::io::ErrorKind::NotFound
                    ) =>
                {
                    false
                }
                Err(error) => panic!("connect to shim: {error}"),
            }
        });
        stream.unwrap()
    }

    fn daemon(&self) -> Daemon {
        let stream = self.connect();
        Daemon {
            reader: BufReader::new(stream.try_clone().unwrap()),
            stream,
        }
    }

    /// What the shim answers to `request` on a connection of its own; empty
    /// when it closes the connection unanswered.
    fn answer(&self, request: &str) -> String {
        let mut stream = self.connect();
        stream
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        let _ = writeln!(stream, "{request}");
        let mut reply = String::new();
        let _ = BufReader::new(stream).read_line(&mut reply);
        reply
    }

    fn ready(&self) -> bool {
        TcpStream::connect(("127.0.0.1", self.ready_port)).is_ok()
    }

    fn exit_code(mut self) -> (i32, String) {
        let deadline = Instant::now() + Duration::from_secs(20);
        let status = loop {
            if let Some(status) = self.child.try_wait().unwrap() {
                break status;
            }
            assert!(Instant::now() < deadline, "the shim did not exit");
            std::thread::sleep(Duration::from_millis(50));
        };
        let mut output = String::new();
        self.child
            .stdout
            .take()
            .unwrap()
            .read_to_string(&mut output)
            .unwrap();
        fs::remove_dir_all(&self.dir).unwrap();
        (status.code().unwrap(), output)
    }
}

struct Daemon {
    stream: UnixStream,
    reader: BufReader<UnixStream>,
}

impl Daemon {
    fn call(&mut self, request: &str) -> serde_json::Value {
        writeln!(self.stream, "{request}").unwrap();
        let mut reply = String::new();
        self.reader.read_line(&mut reply).unwrap();
        serde_json::from_str(&reply).unwrap()
    }

    fn start(&mut self) -> i32 {
        self.call(r#""Start""#)["Started"]["pid"].as_i64().unwrap() as i32
    }
}

fn alive(pid: i32) -> bool {
    Path::new(&format!("/proc/{pid}/stat")).exists()
        && !fs::read_to_string(format!("/proc/{pid}/stat"))
            .unwrap_or_default()
            .contains(") Z ")
}

#[test]
fn the_server_starts_only_when_told_and_its_exit_code_is_the_shims() {
    let shim = Shim::start(
        "exit",
        &[],
        &["sh", "-c", "echo from the server; sleep 0.3; exit 7"],
    );
    let mut daemon = shim.daemon();
    assert_eq!(
        daemon.call(r#""State""#),
        serde_json::json!({"State": {"started": false, "serving": false, "phase": "Waiting"}})
    );
    let pid = daemon.start();
    assert!(pid > 0);
    assert_eq!(
        daemon.call(r#""State""#),
        serde_json::json!({"State": {"started": true, "serving": false, "phase": "Running"}})
    );
    assert!(daemon.call(r#""Start""#)["Refused"]["reason"].is_string());
    let (code, output) = shim.exit_code();
    assert_eq!(code, 7);
    assert!(output.contains("from the server"), "{output}");
}

#[test]
fn the_server_runs_in_its_own_session() {
    let shim = Shim::start("session", &[], &["sleep", "30"]);
    let mut daemon = shim.daemon();
    let pid = daemon.start();
    let stat = fs::read_to_string(format!("/proc/{pid}/stat")).unwrap();
    let fields: Vec<&str> = stat.rsplit(") ").next().unwrap().split(' ').collect();
    assert_eq!(fields[2], pid.to_string(), "process group");
    assert_eq!(fields[3], pid.to_string(), "session");
    assert_eq!(daemon.call(r#""Fail""#), serde_json::json!("Done"));
    let (code, _) = shim.exit_code();
    assert_eq!(code, 1);
    wait_until("the server to stop", || !alive(pid));
}

#[test]
fn serving_opens_the_readiness_port() {
    let shim = Shim::start("ready", &[], &["sleep", "30"]);
    let mut daemon = shim.daemon();
    daemon.start();
    assert!(!shim.ready());
    assert_eq!(daemon.call(r#""Serving""#), serde_json::json!("Done"));
    assert!(shim.ready());
    assert!(shim.ready());
    let mut probe = TcpStream::connect(("127.0.0.1", shim.ready_port)).unwrap();
    probe
        .write_all(b"GET /health HTTP/1.1\r\nHost: pod\r\n\r\n")
        .unwrap();
    let mut answer = String::new();
    probe.read_to_string(&mut answer).unwrap();
    assert!(answer.starts_with("HTTP/1.1 200 OK\r\n"), "{answer:?}");
    assert_eq!(
        daemon.call(r#""State""#),
        serde_json::json!({"State": {"started": true, "serving": true, "phase": "Serving"}})
    );
    daemon.call(r#""Fail""#);
    shim.exit_code();
}

#[test]
fn a_released_server_may_exit_and_an_adopted_one_takes_its_place() {
    let pidfile =
        std::env::temp_dir().join(format!("snapshotd-shim-orphan-{}", std::process::id()));
    let shim = Shim::start(
        "adopt",
        &[],
        &[
            "sh",
            "-c",
            "setsid sleep 2 & echo $! > \"$0\"; sleep 0.5; exit 3",
            pidfile.to_str().unwrap(),
        ],
    );
    let mut daemon = shim.daemon();
    daemon.start();
    assert_eq!(daemon.call(r#""Release""#), serde_json::json!("Done"));
    wait_until("the orphan's PID", || {
        fs::read_to_string(&pidfile).is_ok_and(|pid| pid.ends_with('\n'))
    });
    let orphan: i32 = fs::read_to_string(&pidfile)
        .unwrap()
        .trim()
        .parse()
        .unwrap();
    std::thread::sleep(Duration::from_millis(800));
    assert!(shim.dir.join("shim.sock").exists());
    assert_eq!(
        daemon.call(&format!(r#"{{"Adopt":{{"pid":{orphan}}}}}"#)),
        serde_json::json!("Done")
    );
    let (code, output) = shim.exit_code();
    assert_eq!(code, 0, "{output}");
    assert!(output.contains("the server exited with 0"), "{output}");
    fs::remove_file(pidfile).unwrap();
}

#[test]
fn an_unreadable_request_is_refused_and_the_shim_goes_on() {
    let shim = Shim::start("garbage", &[], &["sleep", "30"]);
    let mut daemon = shim.daemon();
    assert!(daemon.call("not json")["Refused"]["reason"].is_string());
    assert!(daemon.call(r#"{"Adopt":{"pid":0}}"#)["Refused"]["reason"].is_string());
    assert!(daemon.start() > 0);
    daemon.call(r#""Fail""#);
    shim.exit_code();
}

#[test]
fn a_second_connection_is_refused_while_the_first_is_open() {
    let shim = Shim::start("second", &[], &["sleep", "30"]);
    let mut first = shim.daemon();
    first.start();
    assert_eq!(
        shim.answer(r#""Fail""#),
        "",
        "a second connection got an answer"
    );
    assert_eq!(
        first.call(r#""State""#),
        serde_json::json!({"State": {"started": true, "serving": false, "phase": "Running"}}),
        "the first connection still holds"
    );
    drop(first);
    let mut next = shim.daemon();
    assert_eq!(
        next.call(r#""State""#),
        serde_json::json!({"State": {"started": true, "serving": false, "phase": "Running"}}),
        "a daemon that reconnects is answered"
    );
    next.call(r#""Fail""#);
    let (code, output) = shim.exit_code();
    assert_eq!(code, 1);
    assert!(
        output.contains("refused a connection while the node daemon's is open"),
        "{output}"
    );
}

#[test]
fn a_process_of_the_container_is_not_answered_as_the_daemon() {
    let shim = Shim::start_as("local", &[], &["sleep", "30"]);
    for request in [
        r#""Start""#,
        r#""Serving""#,
        r#""Fail""#,
        r#"{"Adopt":{"pid":1}}"#,
    ] {
        assert_eq!(shim.answer(request), "", "{request} was answered");
    }
    assert!(!shim.ready(), "the readiness port opened");
    std::thread::sleep(Duration::from_millis(300));
    // SAFETY: sending a signal to a child this test owns.
    assert_eq!(
        unsafe { libc::kill(shim.child.id() as i32, libc::SIGTERM) },
        0
    );
    let (code, output) = shim.exit_code();
    assert_eq!(code, 0, "the shim was told to fail: {output}");
    assert!(
        output.contains(&format!(
            "refused a connection from process {} of this container",
            std::process::id()
        )),
        "{output}"
    );
    assert!(!output.contains("started the server"), "{output}");
}

#[test]
fn only_a_released_servers_restored_child_is_adopted() {
    let pidfile =
        std::env::temp_dir().join(format!("snapshotd-shim-grandchild-{}", std::process::id()));
    let shim = Shim::start(
        "lineage",
        &[],
        &[
            "sh",
            "-c",
            "sleep 30 & echo $! > \"$0\"; exec sleep 30",
            pidfile.to_str().unwrap(),
        ],
    );
    let mut daemon = shim.daemon();
    let server = daemon.start();
    let refused = |daemon: &mut Daemon, pid: i32| {
        daemon.call(&format!(r#"{{"Adopt":{{"pid":{pid}}}}}"#))["Refused"]["reason"]
            .as_str()
            .unwrap_or_default()
            .to_string()
    };
    let running = refused(&mut daemon, server);
    assert!(running.contains("the server is running"), "{running}");
    assert_eq!(daemon.call(r#""Release""#), serde_json::json!("Done"));
    wait_until("the server's child", || {
        fs::read_to_string(&pidfile).is_ok_and(|pid| pid.ends_with('\n'))
    });
    let grandchild: i32 = fs::read_to_string(&pidfile)
        .unwrap()
        .trim()
        .parse()
        .unwrap();
    let stranger = refused(&mut daemon, std::process::id() as i32);
    assert!(stranger.contains("not of the shim"), "{stranger}");
    let unborn = refused(&mut daemon, i32::MAX);
    assert!(unborn.contains("is gone"), "{unborn}");
    let zero = refused(&mut daemon, 0);
    assert!(zero.contains("not a process ID"), "{zero}");
    // SAFETY: stopping a process this test started through the shim.
    assert_eq!(unsafe { libc::kill(server, libc::SIGKILL) }, 0);
    wait_until("the server's child to be the shim's", || {
        fs::read_to_string(format!("/proc/{grandchild}/stat"))
            .is_ok_and(|stat| stat.contains(&format!(") S {} ", shim.child.id())))
    });
    let follower = refused(&mut daemon, grandchild);
    assert!(follower.contains("a server leads its own"), "{follower}");
    assert_eq!(
        daemon.call(r#""State""#),
        serde_json::json!({"State": {"started": true, "serving": false, "phase": "Released"}})
    );
    daemon.call(r#""Fail""#);
    shim.exit_code();
    // SAFETY: stopping a process this test started through the shim.
    unsafe { libc::kill(grandchild, libc::SIGKILL) };
    fs::remove_file(pidfile).unwrap();
}

#[test]
fn without_a_daemon_the_server_starts_and_is_ready_once_it_listens() {
    let port = free_port();
    let listen = format!(
        "import socket, time; s = socket.socket(); s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1); time.sleep(0.5); s.bind(('127.0.0.1', {port})); s.listen(); time.sleep(30)"
    );
    let shim = Shim::start(
        "alone",
        &["--daemon-wait-s", "0", "--port", &port.to_string()],
        &["python3", "-c", &listen],
    );
    assert!(!shim.ready());
    wait_until("readiness", || shim.ready());
    // SAFETY: sending a signal to a child this test owns.
    assert_eq!(
        unsafe { libc::kill(shim.child.id() as i32, libc::SIGTERM) },
        0
    );
    let (code, output) = shim.exit_code();
    assert_eq!(code, 0, "{output}");
    assert!(output.contains("no node daemon"), "{output}");
}

#[test]
fn termination_stops_the_server_and_exits_cleanly() {
    let shim = Shim::start("term", &[], &["sleep", "30"]);
    let mut daemon = shim.daemon();
    let pid = daemon.start();
    // SAFETY: sending a signal to a child this test owns.
    assert_eq!(
        unsafe { libc::kill(shim.child.id() as i32, libc::SIGTERM) },
        0
    );
    let (code, output) = shim.exit_code();
    assert_eq!(code, 0, "{output}");
    assert!(!alive(pid));
}

#[test]
fn losing_the_daemon_after_release_restarts_instead_of_hanging() {
    let shim = Shim::start(
        "lost-release",
        &["--daemon-wait-s", "1"],
        &["sh", "-c", "sleep 0.5"],
    );
    let mut daemon = shim.daemon();
    daemon.start();
    daemon.call(r#""Release""#);
    drop(daemon);
    let began = Instant::now();
    let (code, log) = shim.exit_code();
    assert_eq!(code, 1, "{log}");
    assert!(began.elapsed() < Duration::from_secs(5));
    assert!(log.contains("node daemon disappeared"), "{log}");
}

#[test]
fn an_operation_expires_even_while_the_daemon_keeps_its_socket_open() {
    let shim = Shim::start("lease", &[], &["sleep", "30"]);
    let mut daemon = shim.daemon();
    assert_eq!(
        daemon.call(r#"{"Begin":{"lease_seconds":1}}"#),
        serde_json::json!("Done")
    );
    let pid = daemon.start();
    assert_eq!(daemon.call(r#""State""#)["State"]["phase"], "Operating");
    let (code, log) = shim.exit_code();
    assert_eq!(code, 1, "{log}");
    assert!(log.contains("operation lease expired"), "{log}");
    wait_until("expired server stops", || !alive(pid));
}

#[test]
fn serving_survives_a_daemon_disconnect_and_clears_the_lease() {
    let shim = Shim::start(
        "serving-disconnect",
        &["--daemon-wait-s", "1"],
        &["sleep", "30"],
    );
    let mut daemon = shim.daemon();
    daemon.call(r#"{"Begin":{"lease_seconds":1}}"#);
    daemon.start();
    daemon.call(r#""Serving""#);
    drop(daemon);
    std::thread::sleep(Duration::from_millis(1500));
    assert!(shim.ready());
    let mut daemon = shim.daemon();
    assert_eq!(daemon.call(r#""State""#)["State"]["phase"], "Serving");
    daemon.call(r#""Fail""#);
    shim.exit_code();
}

#[test]
fn reconnect_exposes_the_interrupted_operation() {
    let shim = Shim::start("interrupted", &[], &["sleep", "30"]);
    let mut daemon = shim.daemon();
    daemon.call(r#"{"Begin":{"lease_seconds":30}}"#);
    daemon.start();
    drop(daemon);
    let mut recovered = shim.daemon();
    assert_eq!(recovered.call(r#""State""#)["State"]["phase"], "Operating");
    assert!(recovered.call(r#"{"Begin":{"lease_seconds":30}}"#)["Refused"].is_object());
    recovered.call(r#""Fail""#);
    shim.exit_code();
}

#[test]
fn shutdown_kills_a_server_that_ignores_term() {
    let shim = Shim::start(
        "stubborn",
        &["--shutdown-timeout-s", "1"],
        &["sh", "-c", "trap '' TERM; echo ready; exec sleep 30"],
    );
    let mut daemon = shim.daemon();
    let pid = daemon.start();
    wait_until("server signal handler", || {
        fs::read_to_string(shim.dir.join("server.log")).is_ok_and(|log| log.contains("ready"))
    });
    // SAFETY: this test owns the shim process.
    unsafe {
        libc::kill(shim.child.id() as i32, libc::SIGTERM);
    }
    let began = Instant::now();
    let (code, log) = shim.exit_code();
    assert_eq!(code, 0, "{log}");
    assert!(began.elapsed() < Duration::from_secs(5));
    wait_until("stubborn server stops", || !alive(pid));
}
