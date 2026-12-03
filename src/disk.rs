//! Device superblocks and cluster initialization.
//!
//! No filesystem is ever created on the devices: `s3cache init` writes one self-describing
//! block per device, and everything else is owned by the layouts described here.
//!
//! Two sizes matter. The I/O block (4KiB) is the unit of every transfer and of the meta
//! device's structures. The allocation unit is the granularity at which space on the data
//! devices is handed out: every object occupies a whole number of units. It is chosen at
//! `init` and recorded in the superblocks, because every node has to agree on it.
//!
//! ```text
//! meta device
//!   block 0              superblock
//!   block 1              leader lease
//!   block 2              redb backend header (logical length + CRC32)
//!   [3, end)             redb B-Tree metadata database
//!
//! data device
//!   unit 0               superblock, in the unit's first block
//!   [1, end)             object extents, in whole units
//! ```

use crate::io::{
    AlignedBuf, BLOCK_SIZE, IO_CHUNK, device_size, open_device, read_range, write_all_at,
};
use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};
use std::fs::File;
use std::path::{Path, PathBuf};
use uuid::Uuid;

pub const META_MAGIC: &str = "S3CACHE_META_V5";
pub const DATA_MAGIC: &str = "S3CACHE_DATA_V2";

/// Allocation unit used when `init` is not given one.
pub const DEFAULT_ALLOC_UNIT: u64 = 64 * 1024;

/// Block indexes of the fixed head of the meta device.
pub const SUPERBLOCK_BLOCK: u64 = 0;
pub const LEASE_BLOCK: u64 = 1;
/// Block storing the `redb` backend's logical length header.
pub const REDB_HEADER_BLOCK: u64 = 2;
/// First block of the `redb` B-Tree database on the meta device.
pub const REDB_DATA_START_BLOCK: u64 = 3;

const MIN_META_BLOCKS: u64 = 128;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DataDiskInfo {
    pub disk_id: u32,
    pub total_size: u64,
    /// Offset of unit 0, whose first block holds the superblock.
    pub data_offset: u64,
}

impl DataDiskInfo {
    /// Bytes available for object extents on this disk: whole units after the superblock.
    pub fn usable(&self, alloc_unit: u64) -> u64 {
        (self.total_size.saturating_sub(self.data_offset) / alloc_unit) * alloc_unit
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MetaSuperblock {
    pub magic: String,
    pub version: u32,
    pub cluster_id: String,
    /// Granularity at which space on the data devices is allocated, in bytes.
    pub alloc_unit: u64,
    pub data_disks: Vec<DataDiskInfo>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DataSuperblock {
    pub magic: String,
    pub version: u32,
    pub cluster_id: String,
    pub disk_id: u32,
    pub alloc_unit: u64,
    pub data_offset: u64,
    pub total_size: u64,
}

/// Who currently holds the meta lock, so that followers can find the leader without configuration.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct LeaseRecord {
    pub leader_id: String,
    pub leader_addr: String,
    pub epoch: u64,
    pub lease_expire_ms: u64,
}

/// Serialize `value` into one block as `[len u32][crc32 u32][payload]` and flush it.
pub fn write_block_json<T: Serialize>(file: &File, block: u64, value: &T) -> Result<()> {
    let payload = serde_json::to_vec(value)?;
    if payload.len() + 8 > BLOCK_SIZE as usize {
        bail!("block {block} payload too large: {} bytes", payload.len());
    }
    let mut buf = AlignedBuf::new(BLOCK_SIZE as usize);
    let b = buf.as_mut_slice();
    b[0..4].copy_from_slice(&(payload.len() as u32).to_le_bytes());
    b[4..8].copy_from_slice(&crc32fast::hash(&payload).to_le_bytes());
    b[8..8 + payload.len()].copy_from_slice(&payload);
    write_all_at(file, buf.as_slice(), block * BLOCK_SIZE)?;
    file.sync_data()?;
    Ok(())
}

/// Read a block written by [`write_block_json`]. `None` means the block is all zero.
pub fn read_block_json<T: for<'de> Deserialize<'de>>(file: &File, block: u64) -> Result<Option<T>> {
    let buf = read_range(file, block * BLOCK_SIZE, BLOCK_SIZE as usize)?;
    let b = buf.as_slice();
    let len = u32::from_le_bytes(b[0..4].try_into().unwrap()) as usize;
    if len == 0 {
        return Ok(None);
    }
    if len + 8 > BLOCK_SIZE as usize {
        bail!("corrupt block {block}: invalid length {len}");
    }
    let expected_crc = u32::from_le_bytes(b[4..8].try_into().unwrap());
    let payload = &b[8..8 + len];
    let actual_crc = crc32fast::hash(payload);
    if expected_crc != actual_crc {
        bail!(
            "corrupt block {block}: crc mismatch (expected {expected_crc:#x}, got {actual_crc:#x})"
        );
    }
    Ok(Some(serde_json::from_slice(payload)?))
}

/// Zero out a block range through aligned buffers.
fn write_zeroes(file: &File, start_block: u64, blocks: u64) -> Result<()> {
    let zero = AlignedBuf::new(IO_CHUNK);
    let per_chunk = (IO_CHUNK / BLOCK_SIZE as usize) as u64;
    let (mut block, mut remaining) = (start_block, blocks);
    while remaining > 0 {
        let n = remaining.min(per_chunk);
        write_all_at(
            file,
            &zero.as_slice()[..(n * BLOCK_SIZE) as usize],
            block * BLOCK_SIZE,
        )?;
        block += n;
        remaining -= n;
    }
    Ok(())
}

/// Make sure a meta device was written by the layout this build reads. Another layout's
/// records must not be interpreted: the tables depend on the slab size, for one, and
/// reading space that is in use as free would hand it out twice.
pub fn check_meta_layout(magic: &str) -> Result<()> {
    if magic == META_MAGIC {
        return Ok(());
    }
    if magic.starts_with("S3CACHE_META_") {
        bail!(
            "it was initialized by another s3cache layout ({magic}) and this build reads {META_MAGIC}; \
             reinitialize it with `init --force`, which discards every cached object"
        );
    }
    bail!("it is not an s3cache meta device (magic {magic})");
}

#[derive(Deserialize)]
struct MagicOnly {
    magic: String,
}

/// Refuse to format over a device that already carries an s3cache superblock.
fn require_uninitialized(path: &Path, file: &File, what: &str) -> Result<()> {
    // A block that fails to parse is leftover garbage, not a filesystem we would destroy.
    if let Ok(Some(MagicOnly { magic })) = read_block_json::<MagicOnly>(file, 0)
        && magic.starts_with("S3CACHE_")
    {
        bail!(
            "{what} {} is already initialized (magic {magic}); use --force to reinitialize",
            path.display()
        );
    }
    Ok(())
}

/// Format one meta device and N data devices as a new cluster.
///
/// `alloc_unit` is the amount of data disk space the smallest object takes up. Larger units
/// fragment less and suit large objects; small objects waste the rest of their unit.
pub fn init_cluster(
    meta_path: &Path,
    data_paths: &[PathBuf],
    force: bool,
    alloc_unit: u64,
) -> Result<MetaSuperblock> {
    if data_paths.is_empty() {
        bail!("at least one data device is required");
    }
    // Every transfer is block aligned, so a unit has to be a whole number of blocks.
    if alloc_unit == 0 || !alloc_unit.is_multiple_of(BLOCK_SIZE) {
        bail!(
            "allocation unit must be a multiple of {} bytes, got {alloc_unit}",
            BLOCK_SIZE
        );
    }

    let meta_file = open_device(meta_path, false)?;
    let meta_size = device_size(&meta_file)?;
    let total_blocks = meta_size / BLOCK_SIZE;
    if total_blocks < MIN_META_BLOCKS {
        bail!(
            "meta device {} is too small: {meta_size} bytes (need at least {} KiB)",
            meta_path.display(),
            MIN_META_BLOCKS * BLOCK_SIZE / 1024
        );
    }
    if !force {
        require_uninitialized(meta_path, &meta_file, "meta device")?;
    }

    let cluster_id = Uuid::new_v4().to_string();
    let mut data_disks = Vec::with_capacity(data_paths.len());
    for (idx, data_path) in data_paths.iter().enumerate() {
        let df = open_device(data_path, false)?;
        let total_size = device_size(&df)?;
        // Unit 0 holds the superblock; at least one more unit has to fit.
        let data_offset = alloc_unit;
        if total_size < 2 * alloc_unit {
            bail!(
                "data device {} is too small: {total_size} bytes (need at least two units of {alloc_unit} bytes)",
                data_path.display()
            );
        }
        if !force {
            require_uninitialized(data_path, &df, "data device")?;
        }
        // The stable disk_id is what lets a node map its own device names onto the cluster's
        // disks: the same volume shows up under a different /dev/nvmeXn1 on every instance.
        let disk_id = (idx + 1) as u32;
        write_block_json(
            &df,
            0,
            &DataSuperblock {
                magic: DATA_MAGIC.to_string(),
                version: 2,
                cluster_id: cluster_id.clone(),
                disk_id,
                alloc_unit,
                data_offset,
                total_size,
            },
        )?;
        data_disks.push(DataDiskInfo {
            disk_id,
            total_size,
            data_offset,
        });
    }

    let sb = MetaSuperblock {
        magic: META_MAGIC.to_string(),
        version: 5,
        cluster_id,
        alloc_unit,
        data_disks,
    };

    // Wipe the lease block and the redb header block (logical_len = 0), then store the
    // superblock last so an interrupted init does not leave a half-formatted device.
    write_zeroes(&meta_file, LEASE_BLOCK, 1)?;
    write_zeroes(&meta_file, REDB_HEADER_BLOCK, 1)?;
    meta_file.sync_data()?;
    write_block_json(&meta_file, SUPERBLOCK_BLOCK, &sb)?;

    Ok(sb)
}
