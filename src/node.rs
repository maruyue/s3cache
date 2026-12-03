//! One s3cache process: a single binary per EC2 instance.
//!
//! Every node serves the same HTTP API. The node holding the exclusive lock on the meta
//! device is the leader and owns all metadata decisions; the others forward the small
//! control-plane calls to it. Object bytes always take the direct local path to the shared
//! data devices.

use crate::data::DataEngine;
use crate::disk::{
    LeaseRecord, MetaSuperblock, SUPERBLOCK_BLOCK, check_meta_layout, read_block_json,
};
use crate::io::open_device;
use crate::lock::{FlockLock, MetaLock, NvmeReservationLock};
use crate::meta::{
    AllocResponse, CasCondition, Extent, MetaError, MetaOptions, MetaReader, MetaStore, ObjectMeta,
    Stats, WriteOp, WriteOutcome, now_ms,
};
use anyhow::{Context, Result, anyhow};
use bytes::Bytes;
use reqwest::StatusCode;
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use std::fs::File;
use std::path::PathBuf;
use std::sync::{Arc, Mutex as TaskMutex};
use std::time::Duration;
use tokio::sync::{RwLock, mpsc, oneshot, watch};
use tracing::{debug, error, info};

#[derive(Debug, Clone)]
pub struct NodeConfig {
    pub node_id: String,
    /// Base URL through which the other nodes reach this one.
    pub advertise_addr: String,
    pub meta_path: PathBuf,
    pub data_paths: Vec<PathBuf>,
    /// Bypass the page cache with O_DIRECT (Linux only).
    pub direct: bool,
    pub use_nvme_lock: bool,
    pub nvme_key: u64,
    pub lease_ttl_ms: u64,
    pub gc_grace_ms: u64,
    pub pending_ttl_ms: u64,
    /// Fraction of data capacity at which eviction starts.
    pub high_watermark: f64,
    /// Fraction of data capacity that eviction shrinks the live set down to.
    pub low_watermark: f64,
    /// Slab page size in bytes; small objects share slabs by power-of-two size class.
    pub slab_size: u64,
    /// In-memory page cache size for the `redb` metadata database, in bytes.
    pub meta_cache_bytes: usize,
    /// Largest object body accepted by PUT.
    pub max_body_bytes: usize,
}

const MAX_GROUP_COMMIT_BATCH: usize = 256;

/// How long a follower waits for the leader to accept a TCP connection. A leader whose whole
/// instance vanished would otherwise hold the request until the overall timeout.
const CONNECT_TIMEOUT_MS: u64 = 1000;

pub struct QueuedWrite {
    op: WriteOp,
    reply: oneshot::Sender<WriteOutcome>,
}

fn spawn_group_commit_worker(
    store: Arc<TaskMutex<MetaStore>>,
    mut rx: mpsc::UnboundedReceiver<QueuedWrite>,
) {
    tokio::task::spawn_blocking(move || {
        while let Some(first) = rx.blocking_recv() {
            let mut ops = Vec::with_capacity(16);
            let mut replies = Vec::with_capacity(16);
            ops.push(first.op);
            replies.push(first.reply);
            while ops.len() < MAX_GROUP_COMMIT_BATCH {
                match rx.try_recv() {
                    Ok(item) => {
                        ops.push(item.op);
                        replies.push(item.reply);
                    }
                    Err(_) => break,
                }
            }
            let outcomes = store.lock().unwrap().apply_write_batch(ops);
            for (reply, outcome) in replies.into_iter().zip(outcomes) {
                let _ = reply.send(outcome);
            }
        }
    });
}

pub enum Role {
    Leader {
        store: Arc<TaskMutex<MetaStore>>,
        reader: MetaReader,
        writer: mpsc::UnboundedSender<QueuedWrite>,
        epoch: u64,
    },
    Follower {
        leader_addr: Option<String>,
        epoch: u64,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HealthStatus {
    pub node_id: String,
    pub role: String,
    pub leader_addr: Option<String>,
    pub epoch: u64,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct AllocRequest {
    pub size: u64,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct CommitRequest {
    pub key: String,
    pub alloc_id: u64,
    pub size: u64,
    pub etag: String,
    pub cas: CasCondition,
}

/// Percent-encode a key so that `?`, `#`, `%` and spaces survive as one path segment.
fn encode_segment(key: &str) -> String {
    let mut out = String::with_capacity(key.len());
    for byte in key.bytes() {
        match byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'.' | b'_' | b'~' => {
                out.push(byte as char)
            }
            _ => out.push_str(&format!("%{byte:02X}")),
        }
    }
    out
}

/// Turn a leader response into a `MetaError`, mirroring the HTTP error mapping.
async fn decode_leader<T: DeserializeOwned>(response: reqwest::Response) -> Result<T, MetaError> {
    let status = response.status();
    if !status.is_success() {
        let text = response.text().await.unwrap_or_default();
        return Err(match status.as_u16() {
            412 => MetaError::CasConflict(text),
            404 => MetaError::NotFound(text),
            400 => MetaError::InvalidAlloc(text),
            507 => MetaError::NoSpace(text),
            503 | 421 => MetaError::Unavailable(text),
            _ => MetaError::Internal(anyhow!("leader answered {status}: {text}")),
        });
    }
    response
        .json::<T>()
        .await
        .map_err(|e| MetaError::Internal(anyhow!("malformed leader response: {e}")))
}

pub struct Node {
    pub cfg: NodeConfig,
    pub data: Arc<DataEngine>,
    lock: Arc<dyn MetaLock>,
    pub role: RwLock<Role>,
    /// Read handle used to discover the leader from the lease block.
    meta_reader: File,
    http_client: reqwest::Client,
}

impl Node {
    pub fn new(cfg: NodeConfig) -> Result<Arc<Self>> {
        cfg.meta_options().validate()?;
        let meta_reader = open_device(&cfg.meta_path, cfg.direct)?;
        let sb = read_block_json::<MetaSuperblock>(&meta_reader, SUPERBLOCK_BLOCK)?.ok_or_else(
            || {
                anyhow!(
                    "meta device {} is not initialized; run `s3cache init` first",
                    cfg.meta_path.display()
                )
            },
        )?;
        check_meta_layout(&sb.magic)
            .with_context(|| format!("meta device {}", cfg.meta_path.display()))?;

        let data = Arc::new(DataEngine::open(&sb, &cfg.data_paths, cfg.direct)?);
        let lock: Arc<dyn MetaLock> = if cfg.use_nvme_lock {
            Arc::new(NvmeReservationLock::new(
                cfg.meta_path.clone(),
                cfg.nvme_key,
            ))
        } else {
            Arc::new(FlockLock::open(&cfg.meta_path)?)
        };
        let http_client = reqwest::Client::builder()
            .connect_timeout(Duration::from_millis(CONNECT_TIMEOUT_MS))
            .timeout(Duration::from_secs(10))
            .build()?;

        Ok(Arc::new(Self {
            cfg,
            data,
            lock,
            role: RwLock::new(Role::Follower {
                leader_addr: None,
                epoch: 0,
            }),
            meta_reader,
            http_client,
        }))
    }

    /// Background loop: renew the lease and do housekeeping as leader, otherwise try to
    /// take over or at least learn who the leader is.
    pub async fn run_election_loop(self: Arc<Self>, mut shutdown_rx: watch::Receiver<bool>) {
        let tick = Duration::from_millis((self.cfg.lease_ttl_ms / 3).max(50));
        loop {
            if let Err(e) = self.election_step().await {
                error!(node = %self.cfg.node_id, error = %format!("{e:#}"), "election step failed");
            }
            let stopped = tokio::select! {
                _ = tokio::time::sleep(tick) => false,
                // A closed channel means the server is gone too, so treat it as a shutdown.
                changed = shutdown_rx.changed() => changed.is_err() || *shutdown_rx.borrow(),
            };
            if stopped {
                self.step_down().await;
                break;
            }
        }
    }

    /// Give up leadership and release the meta lock.
    async fn step_down(&self) {
        if !matches!(*self.role.read().await, Role::Leader { .. }) {
            return;
        }
        let mut role = self.role.write().await;
        if let Role::Leader { epoch, .. } = &*role {
            let _ = self.lock.release();
            info!(node = %self.cfg.node_id, epoch, "released the meta lock");
        }
        *role = Role::Follower {
            leader_addr: None,
            epoch: 0,
        };
    }

    async fn election_step(&self) -> Result<()> {
        let leader = match &*self.role.read().await {
            Role::Leader { store, epoch, .. } => Some((Arc::clone(store), *epoch)),
            Role::Follower { .. } => None,
        };
        let Some((store, epoch)) = leader else {
            return self.try_become_leader().await;
        };

        let lease = LeaseRecord {
            leader_id: self.cfg.node_id.clone(),
            leader_addr: self.cfg.advertise_addr.clone(),
            epoch,
            lease_expire_ms: now_ms() + self.cfg.lease_ttl_ms,
        };
        // The store lock is held for the flush, so keep it off the async worker threads.
        let (data, node_id) = (Arc::clone(&self.data), self.cfg.node_id.clone());
        tokio::task::spawn_blocking(move || -> Result<()> {
            let mut store = store.lock().unwrap();
            store.maintain();
            // EBS volumes can grow while attached. Whatever this host's kernel reports is
            // adopted at once; a host that has not rescanned is refused until it has.
            for (disk_id, size) in store.observe_disk_sizes(&data.device_sizes())? {
                info!(node = %node_id, disk_id, size, "data device grew; its new space is in use");
            }
            store.write_lease(&lease)
        })
        .await
        .context("lease renewal task panicked")??;
        Ok(())
    }

    async fn try_become_leader(&self) -> Result<()> {
        // The exclusive lock decides leadership, never the lease timestamp: a leader that
        // stalls while still holding the lock blocks everyone else, so two writers are
        // impossible even if the lease on disk has long expired.
        if !self.lock.try_acquire()? {
            match MetaStore::read_lease_from(&self.meta_reader) {
                Ok(Some(lease)) => {
                    *self.role.write().await = Role::Follower {
                        leader_addr: Some(lease.leader_addr),
                        epoch: lease.epoch,
                    };
                }
                Ok(None) => {}
                Err(e) => {
                    debug!(node = %self.cfg.node_id, error = %e, "could not read the leader lease")
                }
            }
            return Ok(());
        }

        let (path, opts) = (self.cfg.meta_path.clone(), self.cfg.meta_options());
        let replayed = tokio::task::spawn_blocking(move || MetaStore::open_and_replay(&path, opts))
            .await
            .context("replay task panicked");
        let store = match replayed {
            Ok(Ok(store)) => store,
            Ok(Err(e)) | Err(e) => {
                error!(node = %self.cfg.node_id, error = %format!("{e:#}"), "replaying the meta device failed; staying a follower");
                let _ = self.lock.release();
                return Ok(());
            }
        };

        let epoch = store.read_lease()?.map(|lease| lease.epoch).unwrap_or(0) + 1;
        let lease = LeaseRecord {
            leader_id: self.cfg.node_id.clone(),
            leader_addr: self.cfg.advertise_addr.clone(),
            epoch,
            lease_expire_ms: now_ms() + self.cfg.lease_ttl_ms,
        };
        if let Err(e) = store.write_lease(&lease) {
            let _ = self.lock.release();
            return Err(e);
        }
        let reader = store.reader();
        let store = Arc::new(TaskMutex::new(store));
        let (tx, rx) = mpsc::unbounded_channel();
        spawn_group_commit_worker(Arc::clone(&store), rx);
        *self.role.write().await = Role::Leader {
            store,
            reader,
            writer: tx,
            epoch,
        };
        info!(node = %self.cfg.node_id, epoch, addr = %self.cfg.advertise_addr, "acquired the meta lock and became leader");
        Ok(())
    }

    pub async fn health(&self) -> HealthStatus {
        let role = self.role.read().await;
        match &*role {
            Role::Leader { epoch, .. } => HealthStatus {
                node_id: self.cfg.node_id.clone(),
                role: "leader".to_string(),
                leader_addr: Some(self.cfg.advertise_addr.clone()),
                epoch: *epoch,
            },
            Role::Follower { leader_addr, epoch } => HealthStatus {
                node_id: self.cfg.node_id.clone(),
                role: "follower".to_string(),
                leader_addr: leader_addr.clone(),
                epoch: *epoch,
            },
        }
    }

    // ---- Control plane: the store itself when leading, the leader's HTTP API otherwise ----

    /// Where to send control-plane calls, taken from the lease block when this node has not
    /// picked a leader up yet.
    async fn leader_addr(&self) -> Result<String, MetaError> {
        let mut role = self.role.write().await;
        match &mut *role {
            // Became the leader in the meantime; its HTTP API is this node's own.
            Role::Leader { .. } => Ok(self.cfg.advertise_addr.clone()),
            Role::Follower { leader_addr, .. } => {
                if leader_addr.is_none() {
                    // A new leader announces itself in the lease block at once, but this
                    // node only looks there on its next election tick, which can be seconds
                    // away. Look now rather than turn requests away until then.
                    match MetaStore::read_lease_from(&self.meta_reader) {
                        Ok(Some(lease)) => *leader_addr = Some(lease.leader_addr),
                        Ok(None) => {}
                        Err(e) => {
                            debug!(node = %self.cfg.node_id, error = %e, "could not read the leader lease")
                        }
                    }
                }
                leader_addr.clone().ok_or_else(|| {
                    MetaError::Unavailable("no leader has been elected yet".to_string())
                })
            }
        }
    }

    /// Send a control-plane call to the leader and return its response.
    ///
    /// A follower learns the leader's address from the lease block on its election ticks only,
    /// so for up to one tick after a failover it may still hold the address of the previous
    /// leader. Whenever that address proves wrong, whether the node is gone or it answers
    /// that it is not the leader, the address is dropped and the call is retried once against
    /// whoever the lease block names now. Nothing is retried while the lease still names the
    /// same node: nobody has taken over yet.
    async fn forward(
        &self,
        build: impl Fn(&reqwest::Client, &str) -> reqwest::RequestBuilder,
    ) -> Result<reqwest::Response, MetaError> {
        let leader = self.leader_addr().await?;
        let sent = build(&self.http_client, &leader).send().await;
        let unreachable = |e: reqwest::Error| {
            MetaError::Unavailable(format!("leader {leader} is unreachable: {e}"))
        };
        let stale = match &sent {
            Ok(response) => response.status() == StatusCode::MISDIRECTED_REQUEST,
            Err(_) => true,
        };
        if !stale {
            return sent.map_err(unreachable);
        }
        self.clear_leader_addr(&leader).await;
        if self.leader_addr().await?.as_str() == leader {
            // Still the same leader, or nobody: report rather than retry.
            return sent.map_err(unreachable);
        }
        let current = self.leader_addr().await?;
        build(&self.http_client, &current)
            .send()
            .await
            .map_err(|e| MetaError::Unavailable(format!("leader {current} is unreachable: {e}")))
    }

    /// Forget a cached leader URL, so that the next lookup reads the lease block again.
    async fn clear_leader_addr(&self, stale: &str) {
        if let Role::Follower { leader_addr, .. } = &mut *self.role.write().await
            && leader_addr.as_deref() == Some(stale)
        {
            *leader_addr = None;
        }
    }

    /// This node's own store, if it is the leader.
    async fn leader_store(&self) -> Option<Arc<TaskMutex<MetaStore>>> {
        match &*self.role.read().await {
            Role::Leader { store, .. } => Some(Arc::clone(store)),
            Role::Follower { .. } => None,
        }
    }

    /// This node's MVCC read handle, if it is the leader (never blocks on the `MetaStore` mutex).
    pub async fn leader_reader(&self) -> Option<MetaReader> {
        match &*self.role.read().await {
            Role::Leader { reader, .. } => Some(reader.clone()),
            Role::Follower { .. } => None,
        }
    }

    /// Submit a durable write (`Commit` or `Delete`) to the leader's Group Commit worker.
    /// Returns `None` if this node is not the leader.
    pub async fn leader_write(&self, op: WriteOp) -> Option<WriteOutcome> {
        let writer = match &*self.role.read().await {
            Role::Leader { writer, .. } => writer.clone(),
            Role::Follower { .. } => return None,
        };
        let (reply_tx, reply_rx) = oneshot::channel();
        if writer
            .send(QueuedWrite {
                op,
                reply: reply_tx,
            })
            .is_err()
        {
            return None;
        }
        reply_rx.await.ok()
    }

    /// Run a metadata operation on this node's own store if it is the leader.
    pub(crate) async fn leader_op<'a, T: Send + 'a>(
        &self,
        op: impl FnOnce(&mut MetaStore) -> Result<T, MetaError> + Send + 'a,
    ) -> Option<Result<T, MetaError>> {
        let store = self.leader_store().await?;
        let result = op(&mut store.lock().unwrap());
        Some(result)
    }

    pub async fn rpc_alloc(&self, size: u64) -> Result<AllocResponse, MetaError> {
        if let Some(result) = self.leader_op(move |store| store.alloc(size)).await {
            return result;
        }
        let response = self
            .forward(|client, leader| {
                client
                    .post(format!("{leader}/_internal/alloc"))
                    .json(&AllocRequest { size })
            })
            .await?;
        decode_leader(response).await
    }

    pub async fn rpc_commit(&self, request: CommitRequest) -> Result<ObjectMeta, MetaError> {
        let CommitRequest {
            key,
            alloc_id,
            size,
            etag,
            cas,
        } = request;
        if let Some(WriteOutcome::Committed(result)) = self
            .leader_write(WriteOp::Commit {
                key: key.clone(),
                alloc_id,
                size,
                etag: etag.clone(),
                cas: cas.clone(),
            })
            .await
        {
            return result;
        }
        let request = CommitRequest {
            key,
            alloc_id,
            size,
            etag,
            cas,
        };
        let response = self
            .forward(|client, leader| {
                client
                    .post(format!("{leader}/_internal/commit"))
                    .json(&request)
            })
            .await?;
        decode_leader(response).await
    }

    pub async fn rpc_get_meta(&self, key: &str) -> Result<ObjectMeta, MetaError> {
        if let Some(reader) = self.leader_reader().await {
            return reader.get(key);
        }
        let segment = encode_segment(key);
        let response = self
            .forward(|client, leader| client.get(format!("{leader}/_internal/meta/{segment}")))
            .await?;
        decode_leader(response).await
    }

    pub async fn rpc_delete(&self, key: &str) -> Result<(), MetaError> {
        if let Some(WriteOutcome::Deleted(result)) = self
            .leader_write(WriteOp::Delete {
                key: key.to_string(),
            })
            .await
        {
            return result;
        }
        let segment = encode_segment(key);
        let response = self
            .forward(|client, leader| client.delete(format!("{leader}/_internal/meta/{segment}")))
            .await?;
        if response.status().is_success() {
            return Ok(());
        }
        decode_leader::<()>(response).await
    }

    pub async fn rpc_list(&self, prefix: &str) -> Result<Vec<ObjectMeta>, MetaError> {
        if let Some(reader) = self.leader_reader().await {
            return Ok(reader.list(prefix));
        }
        let response = self
            .forward(|client, leader| {
                client
                    .get(format!("{leader}/_internal/list"))
                    .query(&[("prefix", prefix)])
            })
            .await?;
        decode_leader(response).await
    }

    pub async fn rpc_stats(&self) -> Result<Stats, MetaError> {
        if let Some(result) = self.leader_op(|store| Ok(store.stats())).await {
            return result;
        }
        let response = self
            .forward(|client, leader| client.get(format!("{leader}/_internal/stats")))
            .await?;
        decode_leader(response).await
    }

    // ---- Object operations ----

    /// Write through the shared volume: reserve an extent, write it locally, publish it.
    pub async fn put_object(
        &self,
        key: String,
        body: Bytes,
        cas: CasCondition,
    ) -> Result<ObjectMeta, MetaError> {
        let size = body.len() as u64;
        let alloc = self.rpc_alloc(size).await?;
        let extent = Extent {
            disk_id: alloc.disk_id,
            offset: alloc.offset,
            alloc_len: alloc.alloc_len,
        };
        // A failed write publishes nothing; the allocation expires and its extent is reclaimed.
        let data = Arc::clone(&self.data);
        let written = key.clone();
        let etag = tokio::task::spawn_blocking(move || data.write_object(&written, &extent, &body))
            .await
            .map_err(|e| MetaError::Internal(anyhow!("data write task panicked: {e}")))??;
        self.rpc_commit(CommitRequest {
            key,
            alloc_id: alloc.alloc_id,
            size,
            etag,
            cas,
        })
        .await
    }

    pub async fn get_object(&self, key: &str) -> Result<(ObjectMeta, Vec<u8>), MetaError> {
        let meta = self.rpc_get_meta(key).await?;
        let to_read = meta.clone();
        let data = Arc::clone(&self.data);
        let bytes = tokio::task::spawn_blocking(move || data.read_object(&to_read))
            .await
            .map_err(|e| MetaError::Internal(anyhow!("data read task panicked: {e}")))??;
        Ok((meta, bytes))
    }
}

impl NodeConfig {
    pub fn meta_options(&self) -> MetaOptions {
        MetaOptions {
            direct: self.direct,
            gc_grace_ms: self.gc_grace_ms,
            pending_ttl_ms: self.pending_ttl_ms,
            high_watermark: self.high_watermark,
            low_watermark: self.low_watermark,
            slab_size: self.slab_size,
            meta_cache_bytes: self.meta_cache_bytes,
        }
    }
}
