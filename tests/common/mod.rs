//! In-process cluster used by the HTTP-level test files: real `Node`s serving the real
//! router on random local ports, sharing the same disk image files.
//!
//! Every `tests/*.rs` file is its own crate, so each one pulls this in with `mod common;`.
//! Nothing here is a test, and no single test file uses all of it: each one is compiled with
//! the helpers another one needed.
//
// For that reason the unused-code lint is off for this file.
#![allow(dead_code)]

use reqwest::StatusCode;
use s3cache::disk::{DEFAULT_ALLOC_UNIT, init_cluster};
use s3cache::http::build_router;
use s3cache::io::DIRECT_SUPPORTED;
use s3cache::meta::{DEFAULT_SLAB_SIZE, Stats};
use s3cache::node::{HealthStatus, Node, NodeConfig};
use std::future::Future;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::Arc;
use std::time::Duration;
use tempfile::TempDir;
use tokio::net::TcpListener;
use tokio::sync::watch;

pub type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

pub const KIB: u64 = 1024;
pub const MIB: u64 = 1024 * 1024;

/// The knobs a test cares about; everything else is what `s3cache serve` defaults to.
#[derive(Clone, Debug)]
pub struct Tuning {
    pub gc_grace_ms: u64,
    pub pending_ttl_ms: u64,
    pub high_watermark: f64,
    pub low_watermark: f64,
    pub slab_size: u64,
    pub max_body_bytes: usize,
}

impl Default for Tuning {
    fn default() -> Self {
        Self {
            gc_grace_ms: 300,
            pending_ttl_ms: 5_000,
            high_watermark: 0.9,
            low_watermark: 0.8,
            slab_size: DEFAULT_SLAB_SIZE,
            max_body_bytes: 256 * MIB as usize,
        }
    }
}

/// Format a cluster with the default 64 KiB allocation unit.
pub fn init(meta: &Path, data: &[PathBuf]) {
    init_cluster(meta, data, false, DEFAULT_ALLOC_UNIT).unwrap();
}

/// A sparse image file of `size_bytes` bytes, the stand-in for a block device.
pub fn create_disk(dir: &TempDir, name: &str, size_bytes: u64) -> PathBuf {
    let path = dir.path().join(name);
    let file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create_new(true)
        .open(&path)
        .unwrap();
    file.set_len(size_bytes).unwrap();
    path
}

/// Make a data device image bigger, the way `modify-volume` followed by a rescan does.
pub fn grow(path: &Path, bytes: u64) {
    std::fs::OpenOptions::new()
        .write(true)
        .open(path)
        .unwrap()
        .set_len(bytes)
        .unwrap();
}

/// Poll `check` until it holds, or panic after ten seconds.
pub async fn eventually<'a>(what: &str, mut check: impl FnMut() -> BoxFuture<'a, bool>) {
    for _ in 0..500 {
        if check().await {
            return;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    panic!("timed out waiting for {what}");
}

/// A running `s3cache` node: its API on a random local port, and its election loop.
pub struct TestNode {
    pub node: Arc<Node>,
    pub addr: String,
    server_shutdown: watch::Sender<bool>,
    server: tokio::task::JoinHandle<()>,
    loop_shutdown: watch::Sender<bool>,
    election: tokio::task::JoinHandle<()>,
}

impl TestNode {
    pub async fn start(node_id: &str, meta: PathBuf, data: Vec<PathBuf>, tuning: Tuning) -> Self {
        Self::serve(node_id, meta, data, tuning, true).await
    }

    /// Serve this node's API without ever running its election loop: it stays a follower
    /// that has not looked for a leader yet.
    pub async fn start_without_election(node_id: &str, meta: PathBuf, data: Vec<PathBuf>) -> Self {
        Self::serve(node_id, meta, data, Tuning::default(), false).await
    }

    async fn serve(
        node_id: &str,
        meta: PathBuf,
        data: Vec<PathBuf>,
        tuning: Tuning,
        elect: bool,
    ) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = format!("http://{}", listener.local_addr().unwrap());
        let cfg = NodeConfig {
            node_id: node_id.to_string(),
            advertise_addr: addr.clone(),
            meta_path: meta,
            data_paths: data,
            // Whichever mode this platform supports, so Linux runs exercise O_DIRECT.
            direct: DIRECT_SUPPORTED,
            use_nvme_lock: false,
            nvme_key: 1,
            lease_ttl_ms: 300,
            gc_grace_ms: tuning.gc_grace_ms,
            pending_ttl_ms: tuning.pending_ttl_ms,
            high_watermark: tuning.high_watermark,
            low_watermark: tuning.low_watermark,
            slab_size: tuning.slab_size,
            meta_cache_bytes: 8 * MIB as usize,
            max_body_bytes: tuning.max_body_bytes,
        };
        let node = Node::new(cfg).unwrap();
        let (loop_shutdown, loop_rx) = watch::channel(false);
        let election = if elect {
            tokio::spawn(node.clone().run_election_loop(loop_rx))
        } else {
            tokio::spawn(async {})
        };
        let app = build_router(node.clone());

        let (server_shutdown, mut server_rx) = watch::channel(false);
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app)
                .with_graceful_shutdown(async move {
                    let _ = server_rx.changed().await;
                })
                .await;
        });
        Self {
            node,
            addr,
            server_shutdown,
            server,
            loop_shutdown,
            election,
        }
    }

    /// Stop the way `s3cache serve` does: drain the server first, then step down.
    pub async fn stop(self) {
        let _ = self.server_shutdown.send(true);
        let _ = self.server.await;
        let _ = self.loop_shutdown.send(true);
        let _ = self.election.await;
    }

    /// Give up leadership but keep serving: the node stays reachable as a follower.
    pub async fn step_down(&self, client: &reqwest::Client) {
        let _ = self.loop_shutdown.send(true);
        wait_for_role(client, self, "follower").await;
    }

    /// Die the way a crash does: nothing is shut down and nothing is stepped down, so the
    /// meta lock is released only because this node's descriptor is closed.
    pub async fn crash(self) {
        self.server.abort();
        self.election.abort();
        let _ = self.server.await;
        let _ = self.election.await;
    }
}

pub async fn leader_of(client: &reqwest::Client, node: &TestNode) -> Option<String> {
    client
        .get(format!("{}/healthz", node.addr))
        .send()
        .await
        .unwrap()
        .json::<HealthStatus>()
        .await
        .unwrap()
        .leader_addr
}

pub async fn has_role(client: &reqwest::Client, node: &TestNode, role: &str) -> bool {
    let Ok(response) = client.get(format!("{}/healthz", node.addr)).send().await else {
        return false;
    };
    match response.json::<HealthStatus>().await {
        Ok(health) => health.role == role,
        Err(_) => false,
    }
}

pub async fn wait_for_role(client: &reqwest::Client, node: &TestNode, role: &str) {
    let what = format!("{} to become {role}", node.node.cfg.node_id);
    eventually(&what, || {
        Box::pin(async { has_role(client, node, role).await })
    })
    .await;
}

pub async fn stats(client: &reqwest::Client, node: &TestNode) -> Stats {
    client
        .get(format!("{}/stats", node.addr))
        .send()
        .await
        .unwrap()
        .json::<Stats>()
        .await
        .unwrap()
}

pub async fn put(
    client: &reqwest::Client,
    node: &TestNode,
    key: &str,
    body: Vec<u8>,
) -> StatusCode {
    client
        .put(format!("{}/objects/{key}", node.addr))
        .body(body)
        .send()
        .await
        .unwrap()
        .status()
}

pub async fn get(client: &reqwest::Client, node: &TestNode, key: &str) -> (StatusCode, Vec<u8>) {
    let response = client
        .get(format!("{}/objects/{key}", node.addr))
        .send()
        .await
        .unwrap();
    let status = response.status();
    (status, response.bytes().await.unwrap().to_vec())
}
