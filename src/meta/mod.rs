//! Leader-side metadata state backed by `redb` directly on the raw meta device.
//!
//! Object metadata (`OBJECTS`, `LRU`, `GC_QUEUE`, `STATE`) lives in Copy-on-Write B-Tree
//! tables inside `redb`, bounded in memory by the page cache size. The allocator's view of
//! every data disk, slab by slab, is persisted in `SLABS` as compact shards and updated in
//! the same write transaction as the objects that occupy the space. A new leader therefore
//! restores the allocators by reading one small shard per few hundred slabs instead of
//! scanning `OBJECTS`.

use crate::disk::{
    LEASE_BLOCK, LeaseRecord, MetaSuperblock, REDB_DATA_START_BLOCK, REDB_HEADER_BLOCK,
    SUPERBLOCK_BLOCK, check_meta_layout, read_block_json, write_block_json,
};
use crate::io::{align_up_to, device_size, open_device};
use crate::redb_backend::{BlockDeviceBackend, IoCounters};

mod batch;
mod shards;
mod slab;

use anyhow::{Context, Result, anyhow, bail};
use batch::{Applied, Batch, PersistedState, persist_state};
use redb::{Database, ReadableDatabase, ReadableTable, TableDefinition};
use serde::{Deserialize, Serialize};
use shards::ShardEditor;
use slab::{SlabAllocator, SlabGeometry};
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::fs::File;
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};
use thiserror::Error;
use tracing::warn;

/// Upper bound on the objects evicted by one pass, so a pass costs a single transaction.
const EVICT_BATCH: usize = 256;

/// Flush buffered `atime_ms` updates to `redb` every 10 seconds (or before eviction).
const ATIME_FLUSH_INTERVAL_MS: u64 = 10_000;
/// Cap buffered `atime_ms` entries so heavy read traffic cannot grow memory unboundedly.
const ATIME_FLUSH_MAX_KEYS: usize = 65_536;

/// Default slab page size (4 MiB). Small objects share slabs by power-of-two size class;
/// large objects take whole consecutive slabs.
pub const DEFAULT_SLAB_SIZE: u64 = 4 * 1024 * 1024;

pub(super) const OBJECTS: TableDefinition<&str, &[u8]> = TableDefinition::new("objects");
pub(super) const LRU: TableDefinition<(u64, &str), ()> = TableDefinition::new("lru");
pub(super) const GC_QUEUE: TableDefinition<(u64, u64), &[u8]> = TableDefinition::new("gc_queue");
/// `(disk_id, shard)` -> the slabs of that shard, see the `slab` module. An absent row
/// describes a shard whose slabs are all free.
pub(super) const SLABS: TableDefinition<(u32, u32), &[u8]> = TableDefinition::new("slabs");
pub(super) const STATE: TableDefinition<&str, &[u8]> = TableDefinition::new("state");
pub(super) const STATE_KEY: &str = "meta";

pub(super) type ObjectsTable<'a> = redb::Table<'a, &'static str, &'static [u8]>;
pub(super) type LruTable<'a> = redb::Table<'a, (u64, &'static str), ()>;
pub(super) type GcTable<'a> = redb::Table<'a, (u64, u64), &'static [u8]>;
pub(super) type SlabsTable<'a> = redb::Table<'a, (u32, u32), &'static [u8]>;

pub(super) fn bincode_cfg() -> impl bincode::config::Config {
    bincode::config::standard().with_fixed_int_encoding()
}

pub(super) fn encode<T: Serialize>(val: &T) -> Result<Vec<u8>, MetaError> {
    bincode::serde::encode_to_vec(val, bincode_cfg())
        .map_err(|e| MetaError::Internal(anyhow!("bincode encode: {e}")))
}

pub(super) fn decode<T: for<'de> Deserialize<'de>>(bytes: &[u8]) -> Result<T, MetaError> {
    let (val, _) = bincode::serde::decode_from_slice(bytes, bincode_cfg())
        .map_err(|e| MetaError::Internal(anyhow!("bincode decode: {e}")))?;
    Ok(val)
}

pub(super) fn db_err(e: impl std::fmt::Display) -> MetaError {
    MetaError::Internal(anyhow!("meta db error: {e}"))
}

/// Round `size` up to the slab allocation length:
/// - Small objects (`<= slab_size / 2`): smallest power-of-two multiple of `alloc_unit`.
/// - Large objects (`> slab_size / 2`): whole multiples of `slab_size`.
pub fn slab_alloc_len(size: u64, alloc_unit: u64, slab_size: u64) -> u64 {
    let units = align_up_to(size, alloc_unit);
    if units <= slab_size / 2 {
        let ratio = (units / alloc_unit).next_power_of_two();
        ratio * alloc_unit
    } else {
        align_up_to(units, slab_size)
    }
}

pub fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

#[derive(Debug, Error)]
pub enum MetaError {
    #[error("precondition failed (CAS conflict): {0}")]
    CasConflict(String),
    #[error("not found: {0}")]
    NotFound(String),
    #[error("invalid allocation id: {0}")]
    InvalidAlloc(String),
    #[error("no space left on data devices: {0}")]
    NoSpace(String),
    #[error("service unavailable: {0}")]
    Unavailable(String),
    #[error("object data does not match its checksum: {0}")]
    ChecksumMismatch(String),
    #[error("internal error: {0}")]
    Internal(#[from] anyhow::Error),
}

impl MetaError {
    /// What went wrong, without the `internal error:` wrapping this type adds itself.
    fn cause(&self) -> String {
        match self {
            MetaError::Internal(err) => format!("{err:#}"),
            other => other.to_string(),
        }
    }

    /// Whether an operation was refused for a reason of its own, so that the rest of its
    /// batch can go ahead.
    fn is_refusal(&self) -> bool {
        matches!(
            self,
            MetaError::InvalidAlloc(_) | MetaError::CasConflict(_) | MetaError::NotFound(_)
        )
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Extent {
    pub disk_id: u32,
    pub offset: u64,
    pub alloc_len: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ObjectMeta {
    pub key: String,
    pub disk_id: u32,
    pub offset: u64,
    pub size: u64,
    pub alloc_len: u64,
    pub etag: String,
    pub version: u64,
    pub updated_ms: u64,
    /// Last time the object was read or written; drives eviction order.
    pub atime_ms: u64,
}

impl ObjectMeta {
    pub fn extent(&self) -> Extent {
        Extent {
            disk_id: self.disk_id,
            offset: self.offset,
            alloc_len: self.alloc_len,
        }
    }
}

/// An allocation handed to a node that is still writing its object.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PendingAlloc {
    pub extent: Extent,
    pub created_ms: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AllocResponse {
    pub alloc_id: u64,
    pub disk_id: u32,
    pub offset: u64,
    pub alloc_len: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum CasCondition {
    None,
    IfNoneMatchAny,
    IfMatch(String),
}

impl CasCondition {
    /// Why `existing`, the object currently stored under `key`, fails this condition.
    fn refusal(&self, key: &str, existing: Option<&ObjectMeta>) -> Option<String> {
        match self {
            CasCondition::None => None,
            CasCondition::IfNoneMatchAny => {
                existing.map(|_| format!("key '{key}' already exists (If-None-Match: *)"))
            }
            CasCondition::IfMatch(expected) => match existing {
                Some(actual) if actual.etag == *expected => None,
                Some(actual) => Some(format!(
                    "etag mismatch for '{key}': expected {expected}, actual {}",
                    actual.etag
                )),
                None => Some(format!("key '{key}' does not exist (If-Match: {expected})")),
            },
        }
    }
}

/// A durable metadata mutation queued for Group Commit.
#[derive(Debug)]
pub enum WriteOp {
    Commit {
        key: String,
        alloc_id: u64,
        size: u64,
        etag: String,
        cas: CasCondition,
    },
    Delete {
        key: String,
    },
}

/// Result of one [`WriteOp`] executed inside a Group Commit batch.
#[derive(Debug)]
pub enum WriteOutcome {
    Committed(Result<ObjectMeta, MetaError>),
    Deleted(Result<(), MetaError>),
}

#[derive(Debug, Clone)]
pub struct MetaOptions {
    /// Bypass the page cache with O_DIRECT (Linux only).
    pub direct: bool,
    /// How long a freed extent stays reserved so readers holding its old location finish first.
    pub gc_grace_ms: u64,
    /// How long an allocation that is never committed is kept before its extent is reclaimed.
    pub pending_ttl_ms: u64,
    /// Fraction of data capacity at which eviction starts.
    pub high_watermark: f64,
    /// Fraction of data capacity that eviction shrinks the live set down to.
    pub low_watermark: f64,
    /// Slab page size in bytes; must be a power-of-two multiple of `alloc_unit` and >= 2 * `alloc_unit`.
    pub slab_size: u64,
    /// In-memory page cache size for the `redb` metadata database, in bytes.
    pub meta_cache_bytes: usize,
}

impl MetaOptions {
    pub fn validate(&self) -> Result<()> {
        let (low, high) = (self.low_watermark, self.high_watermark);
        if !(0.0 < low && low <= high && high <= 1.0) {
            bail!("watermarks must satisfy 0 < low ({low}) <= high ({high}) <= 1");
        }
        Ok(())
    }
}

/// Point-in-time counters, served by `GET /stats`.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct Stats {
    pub object_count: u64,
    /// Bytes held by live objects.
    pub live_bytes: u64,
    /// Bytes reserved by allocations that are still being written.
    pub pending_bytes: u64,
    /// Bytes freed but still inside their grace period.
    pub gc_bytes: u64,
    pub free_bytes: u64,
    /// Granularity at which the data devices are allocated.
    pub alloc_unit: u64,
    /// Recorded size of every data device in bytes; devices can grow after `init`.
    pub disk_sizes: Vec<u64>,
    pub capacity_bytes: u64,
    pub high_watermark_bytes: u64,
    pub low_watermark_bytes: u64,
    /// Objects removed by eviction since the cluster was created.
    pub evicted_total: u64,
}

/// Lock-free (MVCC) read handle into the leader's `redb` database.
///
/// `redb` supports concurrent `ReadTransaction`s while a `WriteTransaction` is committing
/// and calling `fdatasync`, so `GET` and `LIST` never block on the `MetaStore` mutex.
#[derive(Clone)]
pub struct MetaReader {
    db: Arc<Database>,
    dirty_atime: Arc<Mutex<HashMap<String, u64>>>,
}

impl MetaReader {
    /// Look an object up via an MVCC read transaction and buffer its access timestamp.
    pub fn get(&self, key: &str) -> Result<ObjectMeta, MetaError> {
        let now = now_ms();
        let mut obj = {
            let rtx = self.db.begin_read().map_err(db_err)?;
            let obj_tbl = rtx.open_table(OBJECTS).map_err(db_err)?;
            let Some(raw) = obj_tbl.get(key).map_err(db_err)? else {
                return Err(MetaError::NotFound(key.to_string()));
            };
            decode::<ObjectMeta>(raw.value())?
        };
        let mut dirty = self.dirty_atime.lock().unwrap();
        let effective = dirty
            .get(key)
            .copied()
            .unwrap_or(obj.atime_ms)
            .max(obj.atime_ms);
        if now > effective {
            if dirty.len() < ATIME_FLUSH_MAX_KEYS || dirty.contains_key(key) {
                dirty.insert(key.to_string(), now);
            }
            obj.atime_ms = now;
        } else {
            obj.atime_ms = effective;
        }
        Ok(obj)
    }

    /// List objects matching `prefix` via an MVCC read transaction.
    pub fn list(&self, prefix: &str) -> Vec<ObjectMeta> {
        let Ok(rtx) = self.db.begin_read() else {
            return Vec::new();
        };
        let Ok(obj_tbl) = rtx.open_table(OBJECTS) else {
            return Vec::new();
        };
        let Ok(iter) = obj_tbl.range(prefix..) else {
            return Vec::new();
        };
        let mut out = Vec::new();
        for entry in iter {
            let Ok((k, v)) = entry else { break };
            if !k.value().starts_with(prefix) {
                break;
            }
            if let Ok(obj) = decode::<ObjectMeta>(v.value()) {
                out.push(obj);
            }
        }
        out
    }
}

pub struct MetaStore {
    lease_file: File,
    db: Arc<Database>,
    /// Reads the metadata backend issues to the meta device.
    io: Arc<crate::redb_backend::IoStats>,
    pub superblock: MetaSuperblock,
    state: PersistedState,
    allocators: Vec<SlabAllocator>,
    alloc_unit: u64,
    slab_size: u64,
    capacity_bytes: u64,
    high_watermark: f64,
    low_watermark: f64,
    high_wm_bytes: u64,
    low_wm_bytes: u64,
    shrink_reported: BTreeMap<u32, u64>,
    gc_grace_ms: u64,
    pending_ttl_ms: u64,
    /// Access timestamps buffered in memory and flushed to `redb` in batches.
    dirty_atime: Arc<Mutex<HashMap<String, u64>>>,
    last_atime_flush_ms: u64,
    /// In-flight allocations kept purely in memory (never written to `redb` until `commit`).
    pending: BTreeMap<u64, PendingAlloc>,
    pending_bytes: u64,
    next_alloc_id: u64,
    /// Grace queue for unpersisted extents (expired pending or CAS-failed), released in memory only.
    pending_gc: VecDeque<(u64, Extent)>,
    pending_gc_bytes: u64,
}

impl MetaStore {
    /// Open the `redb` metadata store on the raw meta device and take over its allocators.
    pub fn open_and_replay(meta_path: &Path, opts: MetaOptions) -> Result<Self> {
        opts.validate()?;
        let lease_file = open_device(meta_path, opts.direct)?;
        let superblock = read_block_json::<MetaSuperblock>(&lease_file, SUPERBLOCK_BLOCK)?
            .ok_or_else(|| {
                anyhow!(
                    "meta device {} is not initialized; run `s3cache init` first",
                    meta_path.display()
                )
            })?;
        check_meta_layout(&superblock.magic)
            .with_context(|| format!("meta device {}", meta_path.display()))?;

        let alloc_unit = superblock.alloc_unit;
        let geo = SlabGeometry::new(alloc_unit, opts.slab_size)?;

        let meta_size = device_size(&lease_file)?;
        let db_file = open_device(meta_path, opts.direct)?;
        let backend =
            BlockDeviceBackend::open(db_file, REDB_HEADER_BLOCK, REDB_DATA_START_BLOCK, meta_size)?;
        let io = backend.counters();
        let db = Database::builder()
            .set_cache_size(opts.meta_cache_bytes)
            .create_with_backend(backend)?;

        // Make sure every table exists and load the cluster's counters.
        let wtx = db.begin_write()?;
        let state = {
            let _ = wtx.open_table(OBJECTS)?;
            let _ = wtx.open_table(LRU)?;
            let _ = wtx.open_table(GC_QUEUE)?;
            let _ = wtx.open_table(SLABS)?;
            let mut st = wtx.open_table(STATE)?;
            // The record is borrowed from the table until it is dropped, so decode it first.
            let stored = st
                .get(STATE_KEY)?
                .map(|raw| decode::<PersistedState>(raw.value()));
            match stored {
                Some(state) => {
                    let state = state?;
                    if state.slab_size != opts.slab_size {
                        bail!(
                            "this cluster was created with a slab size of {} bytes and cannot be opened with {}; start every node with `--slab-size {}`",
                            state.slab_size,
                            opts.slab_size,
                            state.slab_size
                        );
                    }
                    state
                }
                None => {
                    let initial = PersistedState {
                        next_version: 1,
                        next_alloc_id: 1,
                        gc_seq: 1,
                        rr_cursor: 0,
                        object_count: 0,
                        live_bytes: 0,
                        pending_bytes: 0,
                        gc_bytes: 0,
                        evicted_total: 0,
                        slab_size: opts.slab_size,
                        disks: superblock.data_disks.clone(),
                    };
                    st.insert(STATE_KEY, encode(&initial)?.as_slice())?;
                    initial
                }
            }
        };
        wtx.commit()?;

        // Take over the allocators from the persisted shards.
        let mut allocators: Vec<SlabAllocator> = state
            .disks
            .iter()
            .map(|disk| {
                SlabAllocator::new(
                    disk.disk_id,
                    disk.data_offset,
                    disk.data_offset + disk.usable(alloc_unit),
                    geo,
                )
            })
            .collect();
        {
            let rtx = db.begin_read()?;
            let shards = rtx.open_table(SLABS)?;
            for entry in shards.iter()? {
                let (k, v) = entry?;
                let (disk_id, shard) = k.value();
                match allocators.iter_mut().find(|a| a.disk_id == disk_id) {
                    Some(allocator) => allocator.restore_shard(shard, v.value())?,
                    None => warn!(
                        disk_id,
                        shard,
                        "ignoring a persisted slab shard of a disk that is not part of the cluster"
                    ),
                }
            }
        }
        for allocator in &mut allocators {
            allocator.rebuild();
        }

        let mut store = Self {
            lease_file,
            db: Arc::new(db),
            io,
            superblock,
            state,
            allocators,
            alloc_unit,
            slab_size: opts.slab_size,
            capacity_bytes: 0,
            high_watermark: opts.high_watermark,
            low_watermark: opts.low_watermark,
            high_wm_bytes: 0,
            low_wm_bytes: 0,
            shrink_reported: BTreeMap::new(),
            gc_grace_ms: opts.gc_grace_ms,
            pending_ttl_ms: opts.pending_ttl_ms,
            dirty_atime: Arc::new(Mutex::new(HashMap::new())),
            last_atime_flush_ms: now_ms(),
            pending: BTreeMap::new(),
            pending_bytes: 0,
            next_alloc_id: 1,
            pending_gc: VecDeque::new(),
            pending_gc_bytes: 0,
        };
        store.refresh_capacity();
        store.run_gc();
        Ok(store)
    }

    /// Reads and read-ahead hits the metadata backend has seen since the store was opened.
    pub fn io_counters(&self) -> IoCounters {
        self.io.snapshot()
    }

    /// Return a cloneable MVCC read handle that can serve `get`/`list` without holding the
    /// `MetaStore` mutex.
    pub fn reader(&self) -> MetaReader {
        MetaReader {
            db: Arc::clone(&self.db),
            dirty_atime: Arc::clone(&self.dirty_atime),
        }
    }

    // ---- Lease ----

    pub fn read_lease_from(file: &File) -> Result<Option<LeaseRecord>> {
        read_block_json(file, LEASE_BLOCK)
    }

    pub fn read_lease(&self) -> Result<Option<LeaseRecord>> {
        Self::read_lease_from(&self.lease_file)
    }

    pub fn write_lease(&self, lease: &LeaseRecord) -> Result<()> {
        write_block_json(&self.lease_file, LEASE_BLOCK, lease)
    }

    // ---- Object operations ----

    /// Reserve one contiguous extent for an object of `size` bytes purely in memory.
    ///
    /// Nothing is written to `redb` until `commit`, cutting metadata write transactions per
    /// PUT in half. If leadership changes before commit, the new leader does not know this
    /// `alloc_id` and its space is automatically free.
    pub fn alloc(&mut self, size: u64) -> Result<AllocResponse, MetaError> {
        let need = slab_alloc_len(size, self.alloc_unit, self.slab_size);
        if need > self.capacity_bytes {
            // Evicting could never make room for it, so leave the cached objects alone.
            return Err(MetaError::NoSpace(format!(
                "an object of {need} bytes does not fit in a cache of {} bytes",
                self.capacity_bytes
            )));
        }
        self.run_gc();
        self.enforce_watermark(need);

        let Some((extent, _disk_pos)) = self.find_extent(need) else {
            self.evict_to_low_watermark()?;
            let largest = self
                .allocators
                .iter()
                .map(SlabAllocator::largest_free)
                .max()
                .unwrap_or(0);
            return Err(MetaError::NoSpace(format!(
                "need one contiguous extent of {need} bytes, largest free extent is {largest}"
            )));
        };

        let alloc_id = self.next_alloc_id;
        self.next_alloc_id += 1;
        self.pending_bytes += extent.alloc_len;
        self.pending.insert(
            alloc_id,
            PendingAlloc {
                extent: extent.clone(),
                created_ms: now_ms(),
            },
        );

        Ok(AllocResponse {
            alloc_id,
            disk_id: extent.disk_id,
            offset: extent.offset,
            alloc_len: extent.alloc_len,
        })
    }

    /// Make the object written into `alloc_id` visible under `key`, subject to `cas`.
    pub fn commit(
        &mut self,
        key: String,
        alloc_id: u64,
        size: u64,
        etag: String,
        cas: CasCondition,
    ) -> Result<ObjectMeta, MetaError> {
        let mut out = self.apply_write_batch(vec![WriteOp::Commit {
            key,
            alloc_id,
            size,
            etag,
            cas,
        }]);
        match out.pop().expect("one op yields one outcome") {
            WriteOutcome::Committed(res) => res,
            WriteOutcome::Deleted(_) => unreachable!(),
        }
    }

    /// Execute a batch of `Commit` and `Delete` operations in a single `redb` write
    /// transaction, with one `fdatasync` for the whole batch.
    ///
    /// An operation refused for a reason of its own (an unknown allocation, a failed
    /// precondition, a missing key) gets its error and leaves the rest alone. Any other
    /// failure abandons the batch: nothing of it is committed, and every operation is told
    /// so. A half-applied batch could store an object without marking its space as taken.
    pub fn apply_write_batch(&mut self, ops: Vec<WriteOp>) -> Vec<WriteOutcome> {
        if ops.is_empty() {
            return Vec::new();
        }
        let commits: Vec<bool> = ops
            .iter()
            .map(|op| matches!(op, WriteOp::Commit { .. }))
            .collect();
        let abandoned = |what: String| -> Vec<WriteOutcome> {
            commits
                .iter()
                .map(|&commit| {
                    let failed = || MetaError::Internal(anyhow!("{what}"));
                    if commit {
                        WriteOutcome::Committed(Err(failed()))
                    } else {
                        WriteOutcome::Deleted(Err(failed()))
                    }
                })
                .collect()
        };

        let wtx = match self.db.begin_write() {
            Ok(wtx) => wtx,
            Err(e) => return abandoned(format!("meta db error: {e}")),
        };
        let mut batch =
            match Batch::open(&wtx, &self.allocators, self.state.clone(), self.gc_grace_ms) {
                Ok(batch) => batch,
                Err(e) => return abandoned(e.cause()),
            };

        let mut outcomes = Vec::with_capacity(ops.len());
        let mut failure: Option<String> = None;
        'ops: for (op, &commit) in ops.into_iter().zip(&commits) {
            let outcome = match op {
                WriteOp::Commit {
                    key,
                    alloc_id,
                    size,
                    etag,
                    cas,
                } => batch
                    .commit(&self.pending, key, alloc_id, size, etag, cas)
                    .map(Ok)
                    .map(WriteOutcome::Committed),
                WriteOp::Delete { key } => {
                    batch.delete(&key).map(|()| WriteOutcome::Deleted(Ok(())))
                }
            };
            match outcome {
                Ok(outcome) => outcomes.push(outcome),
                Err(e) if e.is_refusal() => outcomes.push(if commit {
                    WriteOutcome::Committed(Err(e))
                } else {
                    WriteOutcome::Deleted(Err(e))
                }),
                Err(e) => {
                    failure = Some(e.cause());
                    break 'ops;
                }
            }
        }
        if let Some(e) = failure {
            return abandoned(e);
        }

        let finished = if batch.wrote {
            batch.finish(&wtx)
        } else {
            Ok(())
        };
        let applied = batch.into_applied();
        // The batch's tables borrowed the transaction, so it could only be committed now.
        let finished = finished.and_then(|()| wtx.commit().map_err(db_err));
        if let Err(e) = finished {
            return abandoned(e.cause());
        }
        let Applied {
            next_state,
            committed,
            cas_failed,
            replaced_keys,
        } = applied;
        self.state = next_state;
        let now = now_ms();
        for alloc_id in committed {
            if let Some(p) = self.pending.remove(&alloc_id) {
                self.pending_bytes -= p.extent.alloc_len;
            }
        }
        for (alloc_id, _extent) in cas_failed {
            // Its space was never persisted as taken, so only memory has to give it back.
            if let Some(p) = self.pending.remove(&alloc_id) {
                self.pending_bytes -= p.extent.alloc_len;
                self.pending_gc_bytes += p.extent.alloc_len;
                self.pending_gc
                    .push_back((now + self.gc_grace_ms, p.extent));
            }
        }
        if !replaced_keys.is_empty() {
            let mut dirty = self.dirty_atime.lock().unwrap();
            for key in replaced_keys {
                dirty.remove(&key);
            }
        }

        outcomes
    }

    /// Look an object up and buffer its access timestamp in memory for batched flushing.
    pub fn get(&self, key: &str) -> Result<ObjectMeta, MetaError> {
        self.reader().get(key)
    }

    /// Persist all buffered `atime_ms` updates to `redb` in a single write transaction.
    pub fn flush_atime(&mut self) {
        let batch: Vec<(String, u64)> = {
            let mut dirty = self.dirty_atime.lock().unwrap();
            if dirty.is_empty() {
                return;
            }
            dirty.drain().collect()
        };
        let Ok(wtx) = self.db.begin_write() else {
            return;
        };
        {
            let Ok(mut obj_tbl) = wtx.open_table(OBJECTS) else {
                return;
            };
            let Ok(mut lru_tbl) = wtx.open_table(LRU) else {
                return;
            };
            for (key, new_atime) in batch {
                let Ok(Some(raw)) = obj_tbl.get(key.as_str()) else {
                    continue;
                };
                let Ok(mut obj) = decode::<ObjectMeta>(raw.value()) else {
                    continue;
                };
                drop(raw);
                if new_atime <= obj.atime_ms {
                    continue;
                }
                let prev = obj.atime_ms;
                obj.atime_ms = new_atime;
                if let Ok(bytes) = encode(&obj) {
                    let _ = lru_tbl.remove((prev, key.as_str()));
                    let _ = lru_tbl.insert((new_atime, key.as_str()), ());
                    let _ = obj_tbl.insert(key.as_str(), bytes.as_slice());
                }
            }
        }
        if wtx.commit().is_ok() {
            self.last_atime_flush_ms = now_ms();
        }
    }

    pub fn delete(&mut self, key: &str) -> Result<(), MetaError> {
        let mut out = self.apply_write_batch(vec![WriteOp::Delete {
            key: key.to_string(),
        }]);
        match out.pop().expect("one op yields one outcome") {
            WriteOutcome::Deleted(res) => res,
            WriteOutcome::Committed(_) => unreachable!(),
        }
    }

    pub fn list(&self, prefix: &str) -> Vec<ObjectMeta> {
        self.reader().list(prefix)
    }

    /// Periodic housekeeping from the leader loop: hand back extents whose grace period ended
    /// and flush buffered `atime_ms` updates every 10 seconds.
    pub fn maintain(&mut self) {
        self.run_gc();
        let has_dirty = !self.dirty_atime.lock().unwrap().is_empty();
        if has_dirty && now_ms().saturating_sub(self.last_atime_flush_ms) >= ATIME_FLUSH_INTERVAL_MS
        {
            self.flush_atime();
        }
    }

    /// Adopt data devices that report a larger size than the cluster has recorded.
    pub fn observe_disk_sizes(
        &mut self,
        observed: &[(u32, u64)],
    ) -> Result<Vec<(u32, u64)>, MetaError> {
        let mut grown = Vec::new();
        for &(disk_id, seen) in observed {
            let Some(disk_pos) = self.state.disks.iter().position(|d| d.disk_id == disk_id) else {
                continue;
            };
            let recorded = self.state.disks[disk_pos].total_size;
            if seen > recorded {
                let mut next_state = self.state.clone();
                next_state.disks[disk_pos].total_size = seen;
                let new_end = next_state.disks[disk_pos].data_offset
                    + next_state.disks[disk_pos].usable(self.alloc_unit);
                // Slabs that appeared are free and absent from every shard, so only the
                // disk's new size has to be stored.
                let wtx = self.db.begin_write().map_err(db_err)?;
                persist_state(&wtx, &next_state).and_then(|()| wtx.commit().map_err(db_err))?;
                self.allocators[disk_pos].grow(new_end);
                self.state = next_state;
                self.refresh_capacity();
                grown.push((disk_id, seen));
            } else if seen < recorded && self.shrink_reported.get(&disk_id) != Some(&seen) {
                self.shrink_reported.insert(disk_id, seen);
                warn!(
                    disk_id,
                    seen, recorded, "data device is smaller than the cluster has recorded"
                );
            }
        }
        Ok(grown)
    }

    fn refresh_capacity(&mut self) {
        self.capacity_bytes = self
            .state
            .disks
            .iter()
            .map(|disk| disk.usable(self.alloc_unit))
            .sum();
        self.high_wm_bytes = (self.capacity_bytes as f64 * self.high_watermark) as u64;
        self.low_wm_bytes = (self.capacity_bytes as f64 * self.low_watermark) as u64;
    }

    pub fn stats(&self) -> Stats {
        Stats {
            object_count: self.state.object_count,
            live_bytes: self.state.live_bytes,
            pending_bytes: self.pending_bytes,
            gc_bytes: self.state.gc_bytes + self.pending_gc_bytes,
            free_bytes: self.allocators.iter().map(|a| a.free_bytes).sum(),
            alloc_unit: self.alloc_unit,
            disk_sizes: self.state.disks.iter().map(|d| d.total_size).collect(),
            capacity_bytes: self.capacity_bytes,
            high_watermark_bytes: self.high_wm_bytes,
            low_watermark_bytes: self.low_wm_bytes,
            evicted_total: self.state.evicted_total,
        }
    }

    // ---- Internal helpers ----

    fn find_extent(&mut self, need: u64) -> Option<(Extent, usize)> {
        let n = self.allocators.len();
        for step in 0..n {
            let idx = (self.state.rr_cursor + step) % n;
            if let Some(extent) = self.allocators[idx].alloc(need) {
                self.state.rr_cursor = (idx + 1) % n;
                return Some((extent, idx));
            }
        }
        None
    }

    fn enforce_watermark(&mut self, incoming_bytes: u64) {
        let reserved = self.state.live_bytes
            + self.pending_bytes
            + self.state.gc_bytes
            + self.pending_gc_bytes;
        if reserved + incoming_bytes <= self.high_wm_bytes {
            return;
        }
        if let Err(err) = self.evict_to_low_watermark() {
            warn!(error = %err, "eviction stopped early");
        }
    }

    /// Evict least-recently-used objects until `live_bytes` is down to the low watermark.
    /// Each pass is one transaction: the objects, their space in the shards, and the
    /// eviction counter are stored together.
    fn evict_to_low_watermark(&mut self) -> Result<u64, MetaError> {
        // Flush buffered access timestamps first so recently-read hot objects are not evicted.
        self.flush_atime();
        let mut evicted = 0u64;
        while self.state.live_bytes > self.low_wm_bytes {
            let keys = self.coldest_keys(self.low_wm_bytes, EVICT_BATCH)?;
            if keys.is_empty() {
                break;
            }
            let wtx = self.db.begin_write().map_err(db_err)?;
            let mut batch =
                Batch::open(&wtx, &self.allocators, self.state.clone(), self.gc_grace_ms)?;
            let mut removed = 0u64;
            for key in &keys {
                removed += u64::from(batch.evict(key)?);
            }
            if removed == 0 {
                // Nothing was stored, so dropping the transaction leaves the device as it was.
                return Ok(evicted);
            }
            batch.finish(&wtx)?;
            let applied = batch.into_applied();
            // The batch's tables borrowed the transaction, so it could only be committed now.
            wtx.commit().map_err(db_err)?;
            self.state = applied.next_state;
            let mut dirty = self.dirty_atime.lock().unwrap();
            for key in applied.replaced_keys {
                dirty.remove(&key);
            }
            evicted += removed;
        }
        Ok(evicted)
    }

    /// Up to `max` keys of the least recently used objects, stopping once removing them
    /// would take `live_bytes` down to `target`.
    fn coldest_keys(&self, target: u64, max: usize) -> Result<Vec<String>, MetaError> {
        let rtx = self.db.begin_read().map_err(db_err)?;
        let lru_tbl = rtx.open_table(LRU).map_err(db_err)?;
        let obj_tbl = rtx.open_table(OBJECTS).map_err(db_err)?;
        let mut keys = Vec::new();
        let mut live = self.state.live_bytes;
        for entry in lru_tbl.iter().map_err(db_err)? {
            if live <= target || keys.len() >= max {
                break;
            }
            let (k, _) = entry.map_err(db_err)?;
            let key = k.value().1;
            if let Some(raw) = obj_tbl.get(key).map_err(db_err)? {
                let obj: ObjectMeta = decode(raw.value())?;
                live = live.saturating_sub(obj.alloc_len);
                keys.push(key.to_string());
            }
        }
        Ok(keys)
    }

    /// Reclaim extents whose grace period has passed and retire abandoned allocations.
    pub fn run_gc(&mut self) {
        let now = now_ms();

        // 1. Retire expired in-memory pending allocations (never persisted to `redb`).
        let expired_ids: Vec<u64> = self
            .pending
            .iter()
            .filter(|(_, p)| now.saturating_sub(p.created_ms) >= self.pending_ttl_ms)
            .map(|(id, _)| *id)
            .collect();
        for alloc_id in expired_ids {
            if let Some(p) = self.pending.remove(&alloc_id) {
                self.pending_bytes -= p.extent.alloc_len;
                self.pending_gc_bytes += p.extent.alloc_len;
                self.pending_gc.push_back((
                    p.created_ms + self.pending_ttl_ms + self.gc_grace_ms,
                    p.extent,
                ));
            }
        }

        // 2. Release unpersisted extents whose grace period has ended (in-memory only).
        while let Some((reclaim_after, _)) = self.pending_gc.front() {
            if *reclaim_after > now {
                break;
            }
            let (_, ext) = self.pending_gc.pop_front().expect("front just checked");
            self.pending_gc_bytes -= ext.alloc_len;
            self.release_in_memory(&ext);
        }

        // 3. Release persisted GC extents, from the shards and from memory alike.
        let due_gc: Vec<((u64, u64), Extent)> = {
            let Ok(rtx) = self.db.begin_read() else {
                return;
            };
            let Ok(tbl) = rtx.open_table(GC_QUEUE) else {
                return;
            };
            let Ok(iter) = tbl.iter() else {
                return;
            };
            let mut out = Vec::new();
            for entry in iter {
                let Ok((k, v)) = entry else { break };
                let (reclaim_after, seq) = k.value();
                if reclaim_after > now {
                    break;
                }
                match decode::<Extent>(v.value()) {
                    Ok(ext) => out.push(((reclaim_after, seq), ext)),
                    Err(e) => {
                        warn!(error = %format!("{e:#}"), "dropping an unreadable garbage-collection entry")
                    }
                }
            }
            out
        };
        if due_gc.is_empty() {
            return;
        }

        let Ok(wtx) = self.db.begin_write() else {
            return;
        };
        let mut next_state = self.state.clone();
        let mut released: Vec<Extent> = Vec::new();
        let marked = (|| -> Result<(), MetaError> {
            let mut gc_tbl = wtx.open_table(GC_QUEUE).map_err(db_err)?;
            let mut shards = ShardEditor::open(&wtx, &self.allocators)?;
            for (gc_key, ext) in &due_gc {
                if gc_tbl.remove(*gc_key).ok().flatten().is_some() {
                    shards.mark(ext, false)?;
                    next_state.gc_bytes -= ext.alloc_len;
                    released.push(ext.clone());
                }
            }
            shards.flush()
        })();
        if marked.is_err() {
            // Nothing is committed; the extents stay queued and the next pass tries again.
            warn!(error = %format!("{marked:#?}"), "freeing garbage-collected space failed; it will be retried");
            return;
        }
        if persist_state(&wtx, &next_state)
            .and_then(|()| wtx.commit().map_err(db_err))
            .is_err()
        {
            return;
        }
        self.state = next_state;
        for ext in released {
            self.release_in_memory(&ext);
        }
    }

    /// Give an extent back to the in-memory allocators. A disagreement here means the
    /// metadata is damaged; it is reported and otherwise left for the next start to settle.
    fn release_in_memory(&mut self, ext: &Extent) {
        match self
            .allocators
            .iter_mut()
            .find(|a| a.disk_id == ext.disk_id)
        {
            Some(allocator) => {
                if let Err(e) = allocator.release(ext.offset, ext.alloc_len) {
                    warn!(
                        error = %format!("{e:#}"),
                        "an extent could not be given back; the space stays unused until the next start"
                    );
                }
            }
            None => warn!(
                disk_id = ext.disk_id,
                "freed extent refers to a disk that is not part of the cluster"
            ),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::slab::{
        Bitset, Slab, SlabGeometry, TAG_FREE, TAG_LARGE_HEAD, TAG_LARGE_LONG, TAG_LARGE_TAIL,
        TAG_SMALL_BITMAP, TAG_SMALL_FULL, decode_shard, encode_record, encode_shard, set_large_run,
        set_slot_occupied,
    };
    use super::*;

    const K: u64 = 4096;
    const SLAB: u64 = 4 * K;

    /// 4 KiB units in 16 KiB slabs: class 0 holds 4 KiB slots (4 of them), class 1 8 KiB
    /// slots (2 of them).
    fn geo() -> SlabGeometry {
        SlabGeometry::new(K, SLAB).unwrap()
    }

    #[test]
    fn slab_alloc_len_rounds_small_to_power_of_two_and_large_to_slab() {
        let u = 64 * 1024;
        let s = 4 * 1024 * 1024;
        assert_eq!(slab_alloc_len(0, u, s), u);
        assert_eq!(slab_alloc_len(100, u, s), u);
        assert_eq!(slab_alloc_len(u + 1, u, s), 2 * u);
        assert_eq!(slab_alloc_len(3 * u, u, s), 4 * u);
        assert_eq!(slab_alloc_len(s / 2, u, s), s / 2);
        assert_eq!(slab_alloc_len(s / 2 + 1, u, s), s);
        assert_eq!(slab_alloc_len(s + 1, u, s), 2 * s);
    }

    #[test]
    fn bitsets_work_inline_and_heap_allocated() {
        let mut narrow = Bitset::new(64);
        assert!(matches!(narrow, Bitset::Narrow(_)));
        let mut wide = Bitset::new(1024);
        assert!(matches!(wide, Bitset::Wide(_)));

        for set in [&mut narrow, &mut wide] {
            let bits = match set {
                Bitset::Narrow(_) => 64,
                Bitset::Wide(_) => 1024,
            };
            assert_eq!(set.first_clear(bits), Some(0));
            set.set(bits - 1);
            set.set(3);
            set.set(bits / 2);
            assert_eq!(set.count_set(bits), 3);
            assert_eq!(set.first_clear(bits), Some(0));
            assert_eq!(set.first_clear(4), Some(0));
            set.set(0);
            assert_eq!(set.first_clear(bits), Some(1));
            assert_eq!(set.first_clear(3), Some(1));
            set.clear(3);
            assert!(!set.get(3));
            assert_eq!(set.count_set(bits), 3);
            assert_eq!(set.count_set(3), 1);
            // Bits beyond `limit` are ignored, as they are for a partial slab.
            assert_eq!(set.count_set(1), 1);
            assert_eq!(set.first_clear(1), None);
        }

        let bytes = narrow.to_le_bytes(8);
        assert_eq!(bytes.len(), 8);
        assert_eq!(Bitset::from_le_bytes(64, &bytes), narrow);
        let bytes = wide.to_le_bytes(128);
        assert_eq!(Bitset::from_le_bytes(1024, &bytes), wide);
    }

    #[test]
    fn slab_records_take_one_byte_unless_the_slab_has_room() {
        let default = SlabGeometry::new(16 * K, 4 * 1024 * 1024).unwrap();
        assert_eq!(default.classes(), 6);
        assert_eq!(default.shard_slabs, 910);
        let g = geo();

        let one = |slab: &Slab| {
            let mut out = Vec::new();
            encode_record(slab, &g, true, &mut out);
            out
        };
        assert_eq!(one(&Slab::Free), [TAG_FREE]);
        assert_eq!(one(&Slab::LargeTail), [TAG_LARGE_TAIL]);
        assert_eq!(one(&Slab::LargeHead { count: 1 }), [TAG_LARGE_HEAD]);
        assert_eq!(one(&Slab::LargeHead { count: 64 }), [TAG_LARGE_HEAD + 63]);
        assert_eq!(
            one(&Slab::LargeHead { count: 65 }),
            [TAG_LARGE_LONG, 65, 0, 0, 0]
        );
        // A full slab is one byte whatever the class; a slab with room carries its bitmap.
        assert_eq!(
            one(&Slab::Small {
                class: 1,
                free_slots: 0,
                used: Bitset::full(2),
            }),
            [TAG_SMALL_FULL + 1]
        );
        let mut used = Bitset::new(4);
        used.set(2);
        let partial = Slab::Small {
            class: 0,
            free_slots: 3,
            used: used.clone(),
        };
        assert_eq!(one(&partial), [TAG_SMALL_BITMAP, 0b100]);

        let full_default = Slab::Small {
            class: 5,
            free_slots: 0,
            used: Bitset::full(2),
        };
        let mut out = Vec::new();
        encode_record(&full_default, &default, true, &mut out);
        assert_eq!(out, [TAG_SMALL_FULL + 5]);
        let mut used = Bitset::new(64);
        used.set(63);
        let mut out = Vec::new();
        encode_record(
            &Slab::Small {
                class: 0,
                free_slots: 63,
                used,
            },
            &default,
            true,
            &mut out,
        );
        assert_eq!(out.len(), 9, "one tag byte and an 8-byte bitmap");

        // Whatever the shape, it decodes back to the same thing.
        for g in [&g, &default] {
            let run = (1..=70)
                .map(|count| Slab::LargeHead { count })
                .chain((0..g.classes()).flat_map(|class| {
                    let mut used = Bitset::new(g.slots(class));
                    used.set(0);
                    [
                        Slab::Small {
                            class,
                            free_slots: 0,
                            used: Bitset::full(g.slots(class)),
                        },
                        Slab::Small {
                            class,
                            free_slots: g.slots(class) - 1,
                            used,
                        },
                    ]
                }))
                .chain([Slab::Free, Slab::LargeTail]);
            let slabs: Vec<Slab> = run.collect();
            let whole_slab = |_: usize, class: u8| g.slots(class);
            let encoded = encode_shard(&slabs, g, &whole_slab);
            assert_eq!(
                decode_shard(&encoded, g, u32::MAX, &whole_slab).unwrap(),
                slabs
            );
        }
    }

    #[test]
    fn a_full_slab_cut_short_by_the_disk_keeps_its_bitmap() {
        let g = geo();
        // Three of the four slots of class 0 exist and are all taken.
        let full_cut = Slab::Small {
            class: 0,
            free_slots: 0,
            used: Bitset::from_words(vec![0b111]),
        };
        let encoded = encode_shard(std::slice::from_ref(&full_cut), &g, &|_, _| 3);
        assert_eq!(encoded, [TAG_SMALL_BITMAP, 0b111], "not the one-byte form");

        // The disk grows and the slab gains its fourth slot, which is free.
        assert_eq!(
            decode_shard(&encoded, &g, 1, &|_, _| 4).unwrap(),
            [Slab::Small {
                class: 0,
                free_slots: 1,
                used: Bitset::from_words(vec![0b111]),
            }]
        );
        // The one-byte form says every slot of the class is taken, which a cut-short slab
        // cannot claim: there the bits past its end would never become free.
        let err = decode_shard(&[TAG_SMALL_FULL], &g, 1, &|_, _| 3).unwrap_err();
        assert!(
            format!("{err:#}").contains("slots it does not have"),
            "{err:#}"
        );
        // A bitmap with a bit set beyond the slab's end is refused for the same reason.
        let err = decode_shard(&[TAG_SMALL_BITMAP, 0b1111], &g, 1, &|_, _| 3).unwrap_err();
        assert!(
            format!("{err:#}").contains("slots it does not have"),
            "{err:#}"
        );
    }

    #[test]
    fn a_shard_may_describe_fewer_slabs_than_the_disk_now_has_but_no_garbage() {
        let g = geo();
        let whole = |_: usize, _class: u8| u32::MAX;
        let encoded = encode_shard(&[Slab::LargeTail, Slab::Free], &g, &whole);

        // The disk grew since this shard was written: the missing slabs are free.
        assert_eq!(
            decode_shard(&encoded, &g, 5, &whole).unwrap(),
            [Slab::LargeTail, Slab::Free]
        );
        let err = decode_shard(&encoded, &g, 1, &whole).unwrap_err();
        assert!(format!("{err:#}").contains("more slabs"), "{err:#}");

        // 0xff is not garbage: it is a large object of 192 slabs. A long run that stops
        // before its count does not parse.
        assert_eq!(
            decode_shard(&[TAG_FREE, 0xff], &g, 5, &whole).unwrap(),
            [Slab::Free, Slab::LargeHead { count: 192 }]
        );
        let err = decode_shard(&[TAG_FREE, TAG_LARGE_LONG, 1, 2], &g, 5, &whole).unwrap_err();
        assert!(format!("{err:#}").contains("ends early"), "{err:#}");
        let err = decode_shard(&[TAG_SMALL_BITMAP], &g, 5, &whole).unwrap_err();
        assert!(format!("{err:#}").contains("ends early"), "{err:#}");
        let err = decode_shard(&[TAG_SMALL_FULL + 2], &g, 5, &whole).unwrap_err();
        assert!(format!("{err:#}").contains("size class"), "{err:#}");
        let err = decode_shard(&[TAG_LARGE_LONG, 1, 0, 0, 0], &g, 5, &whole).unwrap_err();
        assert!(format!("{err:#}").contains("short run"), "{err:#}");
    }

    #[test]
    fn decoding_counts_free_slots_against_the_disk_as_it_is_now() {
        let g = geo();
        let mut used = Bitset::new(4);
        used.set(0);
        let encoded = encode_shard(
            &[Slab::Small {
                class: 0,
                free_slots: 3,
                used: used.clone(),
            }],
            &g,
            &|_, _| 4,
        );
        let first = decode_shard(&encoded, &g, 1, &|_, _| 4).unwrap().remove(0);
        assert_eq!(
            first,
            Slab::Small {
                class: 0,
                free_slots: 3,
                used: used.clone()
            }
        );
        // A partial slab that holds all it can is full, though its bitmap has clear bits.
        let first = decode_shard(&encoded, &g, 1, &|_, _| 1).unwrap().remove(0);
        assert_eq!(
            first,
            Slab::Small {
                class: 0,
                free_slots: 0,
                used: used.clone()
            }
        );
        // An occupied slot beyond the end of the slab is a contradiction, not a free slab.
        let err = decode_shard(&encoded, &g, 1, &|_, _| 0).unwrap_err();
        assert!(
            format!("{err:#}").contains("slots it does not have"),
            "{err:#}"
        );
    }

    #[test]
    fn empty_slab_returns_to_free_pool_for_other_classes_and_large_objects() {
        let mut a = SlabAllocator::new(1, K, K + 2 * SLAB, geo());
        assert_eq!(a.free_bytes, 2 * SLAB);
        assert_eq!(a.largest_free(), 2 * SLAB);

        let s0: Vec<Extent> = (0..4).map(|_| a.alloc(K).unwrap()).collect();
        assert_eq!(a.free_bytes, SLAB);
        assert_eq!(a.largest_free(), SLAB);

        for ext in &s0 {
            a.release(ext.offset, ext.alloc_len).unwrap();
        }
        assert_eq!(a.free_bytes, 2 * SLAB);
        assert_eq!(a.largest_free(), 2 * SLAB);

        let big = a.alloc(2 * SLAB).unwrap();
        assert_eq!((big.offset, big.alloc_len), (K, 2 * SLAB));
        assert_eq!(a.free_bytes, 0);
        assert!(a.alloc(K).is_none());

        a.release(big.offset, big.alloc_len).unwrap();
        assert_eq!(a.free_bytes, 2 * SLAB);
    }

    #[test]
    fn mixed_small_and_large_objects_do_not_fragment_each_other() {
        let mut a = SlabAllocator::new(1, K, K + 4 * SLAB, geo());
        let s1 = a.alloc(K).unwrap();
        let l1 = a.alloc(SLAB).unwrap();
        let s2 = a.alloc(K).unwrap();
        let l2 = a.alloc(SLAB).unwrap();
        assert_eq!(s2.offset, s1.offset + K);
        assert_eq!(l1.offset, K + SLAB);
        assert_eq!(l2.offset, K + 2 * SLAB);

        a.release(l1.offset, l1.alloc_len).unwrap();
        a.release(l2.offset, l2.alloc_len).unwrap();
        assert_eq!(a.largest_free(), 3 * SLAB);
        let huge = a.alloc(3 * SLAB).unwrap();
        assert_eq!(huge.offset, K + SLAB);
    }

    #[test]
    fn grow_extends_partial_slab_and_adds_new_slabs() {
        let mut a = SlabAllocator::new(1, K, 4 * K, geo());
        let _ = a.alloc(K).unwrap();
        let _ = a.alloc(K).unwrap();
        let _ = a.alloc(K).unwrap();
        assert!(a.alloc(K).is_none());

        a.grow(K + 2 * SLAB);
        assert_eq!(a.free_bytes, K + SLAB);
        let e3 = a.alloc(K).unwrap();
        assert_eq!(e3.offset, 4 * K);
        let big = a.alloc(SLAB).unwrap();
        assert_eq!(big.offset, K + SLAB);
    }

    #[test]
    fn what_a_partial_slab_leaves_over_is_never_handed_out_or_counted_as_free() {
        // A 4 KiB superblock, one whole slab and a second one cut short to 3 KiB: class 1
        // (8 KiB slots) fits a single slot into it and 1 KiB is left over.
        let mut a = SlabAllocator::new(1, K, 8 * K, geo());
        assert_eq!(a.free_bytes, 7 * K);
        a.alloc(2 * K).unwrap();
        a.alloc(2 * K).unwrap();
        let cut = a.alloc(2 * K).unwrap();
        assert_eq!(cut.offset, 5 * K);
        assert_eq!(a.free_bytes, 0, "the leftover KiB is not free space");
        assert!(a.alloc(K).is_none(), "and nothing else fits either");

        // Once that slab is free again its whole length is back.
        a.release(cut.offset, cut.alloc_len).unwrap();
        assert_eq!(a.free_bytes, 3 * K);
        assert_eq!(a.alloc(K).unwrap().offset, 5 * K);
        assert_eq!(a.alloc(K).unwrap().offset, 6 * K);
        assert_eq!(a.alloc(K).unwrap().offset, 7 * K);
        assert!(a.alloc(K).is_none());
    }

    #[test]
    fn growing_a_free_cut_short_slab_counts_the_new_space_once() {
        // A 4 KiB superblock, then a slab cut short to 3 KiB.
        let mut a = SlabAllocator::new(1, K, 4 * K, geo());
        assert_eq!(a.free_bytes, 3 * K);
        let end = 4 * K + 5 * SLAB + 2 * K;
        a.grow(end);
        assert_eq!(a.slabs.len(), 7);
        assert_eq!(a.free_bytes, end - K, "exactly what the disk holds");
        // The first slab is whole now, so a large object fits into it.
        let big = a.alloc(SLAB).unwrap();
        assert_eq!((big.offset, big.alloc_len), (K, SLAB));
        assert_eq!(a.free_bytes, end - K - SLAB);
    }

    #[test]
    fn growing_gives_a_cut_short_slab_its_missing_slots() {
        let mut a = SlabAllocator::new(1, K, 7 * K, geo());
        a.alloc(2 * K).unwrap();
        a.alloc(2 * K).unwrap();
        let first = a.alloc(2 * K).unwrap();
        assert_eq!(first.offset, 5 * K);
        assert!(a.alloc(2 * K).is_none());
        a.grow(9 * K);
        let second = a.alloc(2 * K).unwrap();
        assert_eq!(second.offset, 7 * K);
        assert!(a.alloc(2 * K).is_none());
        assert_eq!(a.free_bytes, 0);
    }

    #[test]
    fn setting_an_occupied_slot_twice_or_freeing_it_twice_is_an_error() {
        let mut slabs = vec![Slab::Free; 4];
        let whole = |_: usize, _: u8| 4;
        set_slot_occupied(&mut slabs, &geo(), 0, K, &whole, true).unwrap();
        let err = set_slot_occupied(&mut slabs, &geo(), 0, K, &whole, true).unwrap_err();
        assert!(format!("{err:#}").contains("occupied already"), "{err:#}");
        // It was the only slot ever taken in its slab, so the slab is free again as a whole.
        assert!(set_slot_occupied(&mut slabs, &geo(), 0, K, &whole, false).unwrap());
        let err = set_slot_occupied(&mut slabs, &geo(), 0, K, &whole, false).unwrap_err();
        assert!(format!("{err:#}").contains("free already"), "{err:#}");

        // A slot that does not start where a slot of its size does, and one in a slab that
        // does not exist.
        let err = set_slot_occupied(&mut slabs, &geo(), SLAB + K / 2, K, &whole, true).unwrap_err();
        assert!(format!("{err:#}").contains("misplaced"), "{err:#}");
        let err = set_slot_occupied(&mut slabs, &geo(), 4 * SLAB, K, &whole, true).unwrap_err();
        assert!(format!("{err:#}").contains("does not exist"), "{err:#}");

        // A large object over slabs that are in use.
        set_slot_occupied(&mut slabs, &geo(), K, K, &whole, true).unwrap();
        let err = set_large_run(&mut slabs, 0, 2, 2, true, true).unwrap_err();
        assert!(format!("{err:#}").contains("in use already"), "{err:#}");
        set_large_run(&mut slabs, 2, 2, 2, true, true).unwrap();
        assert_eq!(slabs[2..], [Slab::LargeHead { count: 2 }, Slab::LargeTail]);
        set_large_run(&mut slabs, 2, 2, 2, true, false).unwrap();
        assert_eq!(slabs[2..], [Slab::Free, Slab::Free]);
    }

    #[test]
    fn a_large_object_is_marked_across_the_slices_that_hold_its_slabs() {
        // Two shards of four slabs each, as the editor sees one disk.
        let mut first = vec![Slab::Free; 4];
        let mut second = vec![Slab::Free; 4];
        // Six slabs from slab 2 of the first shard: two there and four in the next.
        set_large_run(&mut first, 2, 6, 2, true, true).unwrap();
        set_large_run(&mut second, 0, 6, 4, false, true).unwrap();
        assert_eq!(first[2..], [Slab::LargeHead { count: 6 }, Slab::LargeTail]);
        assert_eq!(second, vec![Slab::LargeTail; 4]);
        // Encoded and decoded again, each shard stands on its own.
        let encoded = encode_shard(&second, &geo(), &|_, _| u32::MAX);
        assert_eq!(
            decode_shard(&encoded, &geo(), 4, &|_, _| u32::MAX).unwrap(),
            second
        );
        // Overlapping or misplaced runs are refused.
        let err = set_large_run(&mut first, 1, 2, 2, true, true).unwrap_err();
        assert!(format!("{err:#}").contains("in use already"), "{err:#}");
        let err = set_large_run(&mut first, 2, 5, 2, true, false).unwrap_err();
        assert!(format!("{err:#}").contains("such an object"), "{err:#}");
        let err = set_large_run(&mut second, 3, 6, 4, false, false).unwrap_err();
        assert!(format!("{err:#}").contains("past the slabs"), "{err:#}");
        // Freed in either order, the slabs are as they were.
        set_large_run(&mut second, 0, 6, 4, false, false).unwrap();
        set_large_run(&mut first, 2, 6, 2, true, false).unwrap();
        assert_eq!(first, vec![Slab::Free; 4]);
        assert_eq!(second, vec![Slab::Free; 4]);
    }

    #[test]
    fn a_slab_costs_little_leader_memory() {
        // The leader keeps one of these per slab of every data disk.
        assert!(
            std::mem::size_of::<Slab>() <= 32,
            "{} bytes per slab",
            std::mem::size_of::<Slab>()
        );
    }

    #[test]
    fn a_slab_is_on_its_class_list_exactly_while_it_has_a_free_slot() {
        let mut a = SlabAllocator::new(1, K, K + 2 * SLAB, geo());
        let objects: Vec<Extent> = (0..8).map(|_| a.alloc(K).unwrap()).collect();
        assert!(a.class_free[0].is_empty(), "both slabs are full");

        // Two objects leave the first slab: it is on the list once, not twice.
        for object in &objects[..2] {
            a.release(object.offset, object.alloc_len).unwrap();
        }
        assert_eq!(a.class_free[0], [0]);
        // The next two objects go exactly there.
        let x = a.alloc(K).unwrap();
        assert_eq!(x.offset, objects[0].offset);
        assert_eq!(a.class_free[0], [0]);
        let y = a.alloc(K).unwrap();
        assert_eq!(y.offset, objects[1].offset);
        assert!(a.class_free[0].is_empty(), "full again");

        // Emptying a slab takes it off the list: it is free for anything now.
        for object in objects[2..].iter().chain([&x, &y]) {
            a.release(object.offset, object.alloc_len).unwrap();
        }
        assert!(a.class_free[0].is_empty());
        assert_eq!(a.free_bytes, 2 * SLAB);
        let whole = a.alloc(2 * SLAB).unwrap();
        assert_eq!(whole.offset, K);
    }

    #[test]
    fn a_class_uses_up_its_own_slabs_before_binding_new_ones() {
        let mut a = SlabAllocator::new(1, K, K + 8 * SLAB, geo());
        let first: Vec<Extent> = (0..4).map(|_| a.alloc(K).unwrap()).collect();
        let second: Vec<Extent> = (0..4).map(|_| a.alloc(K).unwrap()).collect();
        // A hole in each of the two slabs.
        a.release(first[2].offset, first[2].alloc_len).unwrap();
        a.release(second[1].offset, second[1].alloc_len).unwrap();
        // Both holes are filled before a third slab is bound to the class.
        let mut holes = [a.alloc(K).unwrap(), a.alloc(K).unwrap()];
        holes.sort_by_key(|extent| extent.offset);
        assert_eq!(holes[0].offset, first[2].offset);
        assert_eq!(holes[1].offset, second[1].offset);
        assert_eq!(a.alloc(K).unwrap().offset, K + 2 * SLAB);
    }

    #[test]
    fn free_runs_join_up_whatever_order_the_objects_leave_in() {
        // Six large objects of two slabs each, side by side.
        let mut a = SlabAllocator::new(1, K, K + 12 * SLAB, geo());
        let objects: Vec<Extent> = (0..6).map(|_| a.alloc(2 * SLAB).unwrap()).collect();
        assert_eq!(a.free_bytes, 0);
        assert!(a.alloc(SLAB).is_none());

        // Every other one leaves: three runs of two slabs.
        for object in [&objects[0], &objects[2], &objects[4]] {
            a.release(object.offset, object.alloc_len).unwrap();
        }
        assert_eq!(a.largest_free(), 2 * SLAB);
        assert!(a.alloc(3 * SLAB).is_none());

        // The rest leave, the middle one first: all twelve slabs are one run again.
        for object in [&objects[3], &objects[1], &objects[5]] {
            a.release(object.offset, object.alloc_len).unwrap();
        }
        assert_eq!(a.largest_free(), 12 * SLAB);
        let whole = a.alloc(12 * SLAB).unwrap();
        assert_eq!((whole.offset, whole.alloc_len), (K, 12 * SLAB));
        assert_eq!(a.free_bytes, 0);
    }

    #[test]
    fn a_large_object_goes_into_the_shortest_run_that_holds_it() {
        // A hole of six slabs, one slab in use, then a hole of three.
        let mut a = SlabAllocator::new(1, K, K + 12 * SLAB, geo());
        let six = a.alloc(6 * SLAB).unwrap();
        let _keep = a.alloc(SLAB).unwrap();
        let three = a.alloc(3 * SLAB).unwrap();
        a.release(six.offset, six.alloc_len).unwrap();
        a.release(three.offset, three.alloc_len).unwrap();
        assert_eq!(a.largest_free(), 6 * SLAB);

        // A three-slab object goes into the hole of three, so that the six stay whole.
        let object = a.alloc(3 * SLAB).unwrap();
        assert_eq!(object.offset, three.offset);
        assert_eq!(a.largest_free(), 6 * SLAB);
        let long = a.alloc(6 * SLAB).unwrap();
        assert_eq!(long.offset, six.offset);
        assert_eq!(a.free_bytes, 2 * SLAB, "never handed out");
    }

    #[test]
    fn a_run_is_never_cut_short_to_the_slabs_a_large_object_can_use() {
        // A whole slab and then one cut to 3 KiB by the end of the disk.
        let mut a = SlabAllocator::new(1, K, K + SLAB + 3 * K, geo());
        assert_eq!(a.largest_free(), SLAB);
        assert!(a.alloc(2 * SLAB).is_none());
        assert_eq!(a.alloc(SLAB).unwrap().offset, K);
        // Only the cut-short slab is left: small objects fit into it, nothing larger.
        assert_eq!(a.largest_free(), 3 * K);
        assert!(a.alloc(SLAB).is_none());
        let small: Vec<Extent> = (0..3).map(|_| a.alloc(K).unwrap()).collect();
        assert_eq!(small[0].offset, K + SLAB);
        assert_eq!(small[2].offset, K + SLAB + 2 * K);
        assert!(a.alloc(K).is_none());
        assert_eq!(a.largest_free(), 0);

        // Given back, it is a free run of no whole slab until the disk grows and makes it
        // whole; then a large object fits into it.
        for object in &small {
            a.release(object.offset, object.alloc_len).unwrap();
        }
        assert_eq!(a.largest_free(), 3 * K);
        assert!(a.alloc(SLAB).is_none());
        a.grow(K + 2 * SLAB);
        assert_eq!(a.largest_free(), SLAB);
        assert_eq!(a.free_bytes, SLAB);
        assert_eq!(a.alloc(SLAB).unwrap().offset, K + SLAB);
        assert_eq!(a.free_bytes, 0);
    }

    #[test]
    fn a_new_leader_rebuilds_the_lists_and_the_runs_from_the_slabs() {
        let g = geo();
        let mut a = SlabAllocator::new(1, K, K + 8 * SLAB, g);
        // A small slab with one slot free, a large object of two slabs, a half-empty small
        // slab, and a hole of one slab.
        let full: Vec<Extent> = (0..4).map(|_| a.alloc(K).unwrap()).collect();
        let _large = a.alloc(2 * SLAB).unwrap();
        let half: Vec<Extent> = (0..2).map(|_| a.alloc(K).unwrap()).collect();
        let hole = a.alloc(SLAB).unwrap();
        // The rest of the disk stays in use, so that no new slab can be bound.
        let _rest: Vec<Extent> = (0..3).map(|_| a.alloc(SLAB).unwrap()).collect();
        assert_eq!(
            a.free_bytes,
            2 * K,
            "the two free slots of the half-empty slab"
        );
        a.release(full[1].offset, full[1].alloc_len).unwrap();
        a.release(hole.offset, hole.alloc_len).unwrap();
        let bytes = encode_shard(&a.slabs, &g, &|_, class| g.slots(class));

        let mut b = SlabAllocator::new(1, K, K + 8 * SLAB, g);
        b.restore_shard(0, &bytes).unwrap();
        b.rebuild();
        assert_eq!(b.free_bytes, a.free_bytes);
        assert_eq!(b.largest_free(), a.largest_free());

        // Both leaders hand out the same three free small slots and the same whole slab,
        // and see the same space afterwards.
        let mut placed = [Vec::new(), Vec::new()];
        for (i, allocator) in [&mut a, &mut b].into_iter().enumerate() {
            // The whole slab first: as long as it is free, small objects could bind it.
            let large = allocator.alloc(SLAB).unwrap();
            assert_eq!(large.offset, hole.offset, "the one free whole slab");
            let small: Vec<Extent> = (0..3).map(|_| allocator.alloc(K).unwrap()).collect();
            assert!(small.iter().all(|extent| extent.alloc_len == K));
            assert!(
                allocator.alloc(K).is_none(),
                "the free small slots are gone"
            );
            placed[i] = small;
        }
        let placement = |extents: &[Extent]| {
            let mut placement: Vec<(u64, u64)> = extents
                .iter()
                .map(|extent| (extent.offset, extent.alloc_len))
                .collect();
            placement.sort_unstable();
            placement
        };
        assert_eq!(
            placement(&placed[0]),
            placement(&placed[1]),
            "the same three slots, whatever order they came in"
        );
        assert_eq!(a.free_bytes, b.free_bytes);
        assert_eq!(a.free_bytes, 0);
        let _ = half;
    }

    #[test]
    fn an_invalid_slab_geometry_is_refused() {
        assert!(SlabGeometry::new(64 * K, 32 * K).is_err());
        assert!(SlabGeometry::new(64 * K, 96 * K).is_err());
        assert!(
            SlabGeometry::new(K, 1 << 43).is_err(),
            "more than 2^30 units in a slab"
        );
        // A unit that is not a power of two still works as long as the slab is a multiple.
        let g = SlabGeometry::new(12 * K, 48 * K).unwrap();
        assert_eq!(g.classes(), 2);
        assert_eq!(g.class_of(24 * K), Some(1));
        assert_eq!(g.class_of(48 * K), None);
    }
}
