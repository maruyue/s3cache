//! The `SLABS` shards a write transaction touches, buffered until [`ShardEditor::flush`].
//!
//! What is persisted describes committed objects only. A slot that is allocated but not yet
//! committed exists in memory alone, so a crash merely forgets it.

use anyhow::anyhow;
use std::collections::BTreeMap;

use redb::{ReadableTable, WriteTransaction};

use super::slab::{
    Slab, SlabAllocator, SlabGeometry, decode_shard, encode_shard, set_large_run, set_slot_occupied,
};
use super::{Extent, MetaError, SLABS, SlabsTable, db_err};

/// The `SLABS` shards a write transaction touches, buffered until [`ShardEditor::flush`].
///
/// What is persisted describes committed objects only. A slot that is allocated but not yet
/// committed exists in memory alone, so a crash merely forgets it.
pub(super) struct ShardEditor<'a> {
    table: SlabsTable<'a>,
    disks: &'a [SlabAllocator],
    buffered: BTreeMap<(u32, u32), Vec<Slab>>,
}

impl<'a> ShardEditor<'a> {
    pub(super) fn open(
        wtx: &'a WriteTransaction,
        disks: &'a [SlabAllocator],
    ) -> Result<Self, MetaError> {
        let table = wtx.open_table(SLABS).map_err(db_err)?;
        Ok(Self {
            table,
            disks,
            buffered: BTreeMap::new(),
        })
    }

    /// Mark the space `extent` occupies as taken, or as free again.
    pub(super) fn mark(&mut self, extent: &Extent, occupied: bool) -> Result<(), MetaError> {
        let disk = self.disk(extent.disk_id)?;
        let (slab_idx, _) = disk.locate(extent.offset);
        let geo = disk.geo;
        let (start, end) = (disk.start, disk.end);

        if geo.class_of(extent.alloc_len).is_some() {
            let shard = Self::shard_of(geo, slab_idx);
            let first = shard as usize * geo.shard_slabs as usize;
            let relative = extent.offset - start - first as u64 * geo.slab_size;
            let slabs = self.shard_mut(disk, shard)?;
            set_slot_occupied(
                slabs,
                &geo,
                relative,
                extent.alloc_len,
                &|i, class| geo.usable_slots(start, end, first + i, class),
                occupied,
            )?;
            return Ok(());
        }

        // A large object may run from one shard into the next: each shard holds its part.
        let count = extent.alloc_len / geo.slab_size;
        let mut first_slab = slab_idx;
        let mut remaining = count as usize;
        let mut head = true;
        while remaining > 0 {
            let shard = Self::shard_of(geo, first_slab);
            let local = first_slab % geo.shard_slabs as usize;
            let slabs = self.shard_mut(disk, shard)?;
            let take = remaining.min(slabs.len().saturating_sub(local));
            set_large_run(slabs, local, count as u32, take, head, occupied)?;
            first_slab += take;
            remaining -= take;
            head = false;
        }
        Ok(())
    }

    fn disk(&self, disk_id: u32) -> Result<&'a SlabAllocator, MetaError> {
        self.disks
            .iter()
            .find(|d| d.disk_id == disk_id)
            .ok_or_else(|| MetaError::Internal(anyhow!("extent refers to unknown disk {disk_id}")))
    }

    fn shard_of(geo: SlabGeometry, slab_idx: usize) -> u32 {
        (slab_idx / geo.shard_slabs as usize) as u32
    }

    /// The slabs shard `shard` of `disk` describes, read from the table the first time they
    /// are asked for in this transaction.
    fn shard_mut(
        &mut self,
        disk: &'a SlabAllocator,
        shard: u32,
    ) -> Result<&mut Vec<Slab>, MetaError> {
        let key = (disk.disk_id, shard);
        if !self.buffered.contains_key(&key) {
            let stored = self.table.get(key).map_err(db_err)?;
            let first = shard as usize * disk.geo.shard_slabs as usize;
            let (start, end, geo) = (disk.start, disk.end, disk.geo);
            let count = disk.shard_count(shard);
            let mut slabs = Vec::new();
            if let Some(guard) = stored {
                slabs = decode_shard(guard.value(), &geo, count, &|i, class| {
                    geo.usable_slots(start, end, first + i, class)
                })?;
            }
            // Slabs the shard does not describe are free: they appeared when the disk grew.
            slabs.resize(count as usize, Slab::Free);
            self.buffered.insert(key, slabs);
        }
        Ok(self.buffered.get_mut(&key).expect("buffered just above"))
    }

    /// Write every touched shard back. A shard with nothing left in it loses its row, which
    /// keeps the table as small as the space in use.
    pub(super) fn flush(&mut self) -> Result<(), MetaError> {
        let disks = self.disks;
        for ((disk_id, shard), slabs) in std::mem::take(&mut self.buffered) {
            let key = (disk_id, shard);
            if slabs.iter().all(|s| *s == Slab::Free) {
                self.table.remove(key).map_err(db_err)?;
            } else {
                let disk = disks.iter().find(|d| d.disk_id == disk_id).ok_or_else(|| {
                    anyhow!("slab shard {shard} refers to unknown disk {disk_id}")
                })?;
                let (start, end, geo) = (disk.start, disk.end, disk.geo);
                let first = shard as usize * geo.shard_slabs as usize;
                let bytes = encode_shard(&slabs, &geo, &|i, class| {
                    geo.usable_slots(start, end, first + i, class)
                });
                self.table.insert(key, bytes.as_slice()).map_err(db_err)?;
            }
        }
        Ok(())
    }
}
