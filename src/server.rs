//! NodeDB server lifecycle management for wire-level benchmarks.
//!
//! Spawns a NodeDB binary as a child process, waits for readiness,
//! and kills it on drop. Used by micro/kv.rs for RESP wire benchmarks.

use std::net::TcpStream;
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

/// Password set via `NODEDB_SUPERUSER_PASSWORD` when spawning the server and
/// used by benchmark clients to authenticate. Shared between `server.rs` and
/// `graph.rs` so the two sides can never silently drift.
pub const BENCH_PASSWORD: &str = "benchpass";

/// A managed NodeDB server process.
///
/// Kills the child on drop. `child` is `None` when this handle merely
/// *borrows* an already-running server (e.g. fluxbench re-execs the bench
/// binary, so only the first invocation actually spawns; later invocations
/// connect to the server the first one started). A borrowed handle never
/// kills anything on drop.
pub struct ManagedServer {
    child: Option<Child>,
}

impl ManagedServer {
    /// Spawn NodeDB with RESP listener on the given port.
    ///
    /// Returns `None` if the binary is not found or fails to start.
    /// Waits up to 10 seconds for the port to become reachable.
    pub fn spawn_resp(port: u16) -> Option<Self> {
        let data_dir = tempfile::tempdir().ok()?;
        let bin = find_nodedb_binary();

        eprintln!("Spawning NodeDB: {bin}");
        let child = Command::new(&bin)
            .env("NODEDB_DATA_DIR", data_dir.path())
            .env("NODEDB_RESP_LISTEN", format!("127.0.0.1:{port}"))
            .env("RUST_LOG", "warn")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .ok()?;

        let server = Self { child: Some(child) };

        // Wait for readiness.
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            if Instant::now() > deadline {
                eprintln!("WARNING: NodeDB not ready in 10s on :{port}");
                break;
            }
            if TcpStream::connect(format!("127.0.0.1:{port}")).is_ok() {
                eprintln!("NodeDB RESP ready on :{port}");
                break;
            }
            std::thread::sleep(Duration::from_millis(100));
        }

        Some(server)
    }

    /// Spawn NodeDB with a pgwire listener on the given port.
    ///
    /// Uses `NODEDB_PORT_PGWIRE` (the env var the binary reads for the pgwire
    /// port, as used by all integration tests). Returns `None` if the binary
    /// is not found or fails to start. Waits up to 15 seconds for the TCP port
    /// to become reachable — graph algo setup may take longer than KV.
    ///
    /// # Already-running server → borrow, don't double-spawn
    /// fluxbench re-execs the bench binary (the bench `main()` runs once per
    /// invocation), so `spawn_pgwire` may be called more than once for a single
    /// `cargo bench`. If a server is already listening on `port`, this BORROWS
    /// it: it does not spawn a second server and its drop kills nothing. The
    /// first invocation that finds the port free is the one that actually spawns
    /// and owns the child. (A stale server left by a crashed prior run will also
    /// be borrowed; the client's authenticated connect will fail loudly with the
    /// auth error if that stale server has different credentials — the signal to
    /// kill it.)
    ///
    /// During the readiness loop the child's exit status is polled every
    /// iteration (`child.try_wait()`); if the child exits before the port is
    /// reachable, we panic rather than reporting a false "ready".
    pub fn spawn_pgwire(port: u16) -> Option<Self> {
        // ── already-running? borrow it ──────────────────────────────────────
        if TcpStream::connect(format!("127.0.0.1:{port}")).is_ok() {
            eprintln!("NodeDB pgwire already up on :{port} (borrowing existing server)");
            return Some(Self { child: None });
        }

        let data_dir = tempfile::tempdir().ok()?;
        let bin = find_nodedb_binary();

        eprintln!("Spawning NodeDB (pgwire): {bin}");
        let mut child = Command::new(&bin)
            .env("NODEDB_DATA_DIR", data_dir.path())
            .env("NODEDB_PORT_PGWIRE", port.to_string())
            // Pin a known superuser password so the bench client can connect.
            // Without this the binary auto-generates a random one on first run.
            // Must match BENCH_PASSWORD used in `crate::graph::GraphFixture::connect`.
            .env("NODEDB_SUPERUSER_PASSWORD", BENCH_PASSWORD)
            .env("RUST_LOG", "warn")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .ok()?;

        // ── readiness loop ──────────────────────────────────────────────────
        // Poll both the TCP port AND the child liveness.  If the child exits
        // before the port is reachable the loop panics rather than treating a
        // stale external listener as "our" server.
        let deadline = Instant::now() + Duration::from_secs(15);
        loop {
            if Instant::now() > deadline {
                let _ = child.kill();
                let _ = child.wait();
                panic!("NodeDB pgwire not ready in 15s on :{port} — aborting bench");
            }

            // Check child health first: if it exited, something went wrong.
            match child.try_wait() {
                Ok(Some(status)) => {
                    panic!(
                        "NodeDB child exited before port :{port} became reachable \
                         (status: {status}) — check RUST_LOG=debug for details"
                    );
                }
                Ok(None) => {} // still running — continue
                Err(e) => {
                    panic!("failed to poll NodeDB child status: {e}");
                }
            }

            if TcpStream::connect(format!("127.0.0.1:{port}")).is_ok() {
                eprintln!("NodeDB pgwire ready on :{port}");
                break;
            }
            std::thread::sleep(Duration::from_millis(100));
        }

        Some(Self { child: Some(child) })
    }
}

impl Drop for ManagedServer {
    fn drop(&mut self) {
        // Only kill a child we actually spawned; borrowed handles own nothing.
        if let Some(child) = self.child.as_mut() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

/// Find the nodedb binary, checking NODEDB_BIN env var and common paths.
fn find_nodedb_binary() -> String {
    if let Ok(bin) = std::env::var("NODEDB_BIN") {
        return bin;
    }
    for p in ["../nodedb/target/release/nodedb", "target/release/nodedb"] {
        if std::path::Path::new(p).exists() {
            return p.to_string();
        }
    }
    "nodedb".to_string()
}
