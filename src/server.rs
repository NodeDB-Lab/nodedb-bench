//! NodeDB server lifecycle management for wire-level benchmarks.
//!
//! Spawns a NodeDB binary as a child process, waits for readiness,
//! and kills it on drop. Used by micro/kv.rs for RESP wire benchmarks.

use std::net::TcpStream;
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

/// A managed NodeDB server process.
///
/// Kills the child on drop. Use `spawn_resp()` for benchmarks that
/// need a RESP listener on a specific port.
pub struct ManagedServer {
    child: Child,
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

        let server = Self { child };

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
}

impl Drop for ManagedServer {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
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
