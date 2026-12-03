//! The tables and the bookkeeping of one Group Commit transaction, plus the persisted
//! cluster state they update.

use redb::{ReadableTable, WriteTransaction};
use std::collections::BTreeMap;

use crate::disk::DataDiskInfo;
use serde::{Deserialize, Serialize};

use super::shards::ShardEditor;
use super::slab::SlabAllocator;
use super::{
    CasCondition, Extent, GC_QUEUE, GcTable, LRU, LruTable, MetaError, OBJECTS, ObjectMeta,
    ObjectsTable, PendingAlloc, STATE, STATE_KEY, db_err, decode, encode, now_ms,
};

/// Global counters and disk list persisted in the `STATE` table.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(super) struct PersistedState {
    pub(super) next_version: u64,
    pub(super) next_alloc_id: u64,
    pub(super) gc_seq: u64,
    pub(super) rr_cursor: usize,
    pub(super) object_count: u64,
    pub(super) live_bytes: u64,
    pub(super) pending_bytes: u64,
    pub(super) gc_bytes: u64,
    pub(super) evicted_total: u64,
    /// The slab size the cluster was created with. It decides how the `SLABS` shards are
    /// laid out, so every node has to be started with the same one.
    pub(super) slab_size: u64,
    pub(super) disks: Vec<DataDiskInfo>,
}

/// The tables and the bookkeeping of one Group Commit transaction.
pub(super) struct Batch<'a> {
    objects: ObjectsTable<'a>,
    lru: LruTable<'a>,
    gc: GcTable<'a>,
    slabs: ShardEditor<'a>,
    /// Counters as they will be once the batch is committed.
    next_state: PersistedState,
    now: u64,
    gc_grace_ms: u64,
    committed: Vec<u64>,
    cas_failed: Vec<(u64, Extent)>,
    /// Keys whose buffered access time no longer applies.
    replaced_keys: Vec<String>,
    pub(super) wrote: bool,
}

impl<'a> Batch<'a> {
    pub(super) fn open(
        wtx: &'a WriteTransaction,
        disks: &'a [SlabAllocator],
        state: PersistedState,
        gc_grace_ms: u64,
    ) -> Result<Self, MetaError> {
        Ok(Self {
            objects: wtx.open_table(OBJECTS).map_err(db_err)?,
            lru: wtx.open_table(LRU).map_err(db_err)?,
            gc: wtx.open_table(GC_QUEUE).map_err(db_err)?,
            slabs: ShardEditor::open(wtx, disks)?,
            next_state: state,
            now: now_ms(),
            gc_grace_ms,
            committed: Vec::new(),
            cas_failed: Vec::new(),
            replaced_keys: Vec::new(),
            wrote: false,
        })
    }

    /// Put an extent no object points at any more in line for reuse once readers that hold
    /// its old location are done.
    fn retire(&mut self, extent: &Extent) -> Result<(), MetaError> {
        let seq = self.next_state.gc_seq;
        self.next_state.gc_seq += 1;
        self.next_state.gc_bytes += extent.alloc_len;
        self.gc
            .insert(
                (self.now + self.gc_grace_ms, seq),
                encode(extent)?.as_slice(),
            )
            .map_err(db_err)?;
        Ok(())
    }

    /// Make the object written into a pending allocation visible under `key`, subject to `cas`.
    pub(super) fn commit(
        &mut self,
        pending: &BTreeMap<u64, PendingAlloc>,
        key: String,
        alloc_id: u64,
        size: u64,
        etag: String,
        cas: CasCondition,
    ) -> Result<ObjectMeta, MetaError> {
        // Everything up to here only refuses the operation and leaves the batch alone.
        if self.committed.contains(&alloc_id)
            || self.cas_failed.iter().any(|(id, _)| *id == alloc_id)
        {
            return Err(MetaError::InvalidAlloc(alloc_id.to_string()));
        }
        let allocation = pending
            .get(&alloc_id)
            .ok_or_else(|| MetaError::InvalidAlloc(alloc_id.to_string()))?;
        let extent = allocation.extent.clone();
        if size > extent.alloc_len {
            return Err(MetaError::InvalidAlloc(format!(
                "{alloc_id}: object of {size} bytes exceeds its {} byte allocation",
                extent.alloc_len
            )));
        }
        let existing = match self.objects.get(key.as_str()).map_err(db_err)? {
            Some(raw) => Some(decode::<ObjectMeta>(raw.value())?),
            None => None,
        };
        if let Some(reason) = cas.refusal(&key, existing.as_ref()) {
            self.cas_failed.push((alloc_id, extent));
            return Err(MetaError::CasConflict(reason));
        }

        // From here on the transaction is being changed: a failure means the whole batch
        // is abandoned, never that this object is stored while its space is not.
        let obj = ObjectMeta {
            key: key.clone(),
            disk_id: extent.disk_id,
            offset: extent.offset,
            size,
            alloc_len: extent.alloc_len,
            etag,
            version: self.next_state.next_version,
            updated_ms: self.now,
            atime_ms: self.now,
        };
        self.next_state.next_version += 1;
        if let Some(old) = existing {
            self.lru
                .remove((old.atime_ms, old.key.as_str()))
                .map_err(db_err)?;
            self.next_state.live_bytes -= old.alloc_len;
            self.retire(&old.extent())?;
        } else {
            self.next_state.object_count += 1;
        }
        self.objects
            .insert(key.as_str(), encode(&obj)?.as_slice())
            .map_err(db_err)?;
        self.lru
            .insert((self.now, key.as_str()), ())
            .map_err(db_err)?;
        self.slabs.mark(&extent, true)?;
        self.next_state.live_bytes += obj.alloc_len;
        self.committed.push(alloc_id);
        self.replaced_keys.push(key);
        self.wrote = true;
        Ok(obj)
    }

    /// Remove an object at a client's request; a missing key is an error.
    pub(super) fn delete(&mut self, key: &str) -> Result<(), MetaError> {
        self.remove(key)?
            .ok_or_else(|| MetaError::NotFound(key.to_string()))?;
        Ok(())
    }

    /// Remove an object to make room and count it as evicted; a missing key is skipped.
    pub(super) fn evict(&mut self, key: &str) -> Result<bool, MetaError> {
        if self.remove(key)?.is_some() {
            self.next_state.evicted_total += 1;
            Ok(true)
        } else {
            Ok(false)
        }
    }

    /// Take an object out of `OBJECTS` and `LRU` and queue its space for reuse. `None` when
    /// there is no such object.
    fn remove(&mut self, key: &str) -> Result<Option<ObjectMeta>, MetaError> {
        // The removed record is borrowed from the table until it is dropped, so decode it
        // before any other table is touched.
        let old: ObjectMeta = {
            let Some(raw) = self.objects.remove(key).map_err(db_err)? else {
                return Ok(None);
            };
            decode(raw.value())?
        };
        self.lru.remove((old.atime_ms, key)).map_err(db_err)?;
        self.next_state.object_count -= 1;
        self.next_state.live_bytes -= old.alloc_len;
        self.retire(&old.extent())?;
        self.replaced_keys.push(key.to_string());
        self.wrote = true;
        Ok(Some(old))
    }

    /// Store the shards and the counters of the batch. The transaction is committed by the
    /// caller once this handle, which borrows it, is gone.
    pub(super) fn finish(&mut self, wtx: &WriteTransaction) -> Result<(), MetaError> {
        self.slabs.flush()?;
        persist_state(wtx, &self.next_state)
    }

    /// Hand back what the caller has to apply in memory, dropping the tables so that the
    /// transaction they borrow is free again.
    pub(super) fn into_applied(self) -> Applied {
        Applied {
            next_state: self.next_state,
            committed: self.committed,
            cas_failed: self.cas_failed,
            replaced_keys: self.replaced_keys,
        }
    }
}

/// What a committed batch changed, for the caller to mirror in memory.
pub(super) struct Applied {
    pub(super) next_state: PersistedState,
    pub(super) committed: Vec<u64>,
    pub(super) cas_failed: Vec<(u64, Extent)>,
    pub(super) replaced_keys: Vec<String>,
}

pub(super) fn persist_state(
    wtx: &WriteTransaction,
    state: &PersistedState,
) -> Result<(), MetaError> {
    let mut tbl = wtx.open_table(STATE).map_err(db_err)?;
    tbl.insert(STATE_KEY, encode(state)?.as_slice())
        .map_err(db_err)?;
    Ok(())
}
