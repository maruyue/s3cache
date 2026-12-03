//! Direct local access to the shared data devices.
//!
//! Object bytes never travel between nodes: every node reads and writes the shared volumes
//! itself. Transfers go through aligned buffers so the devices can run with O_DIRECT, which
//! keeps each node's page cache out of the picture.
//!
//! Every host sees a volume through its own kernel. After the volume is grown, a host whose
//! kernel has not rescanned it still reports the old size, so each transfer first checks
//! that this host's device reaches the object. Rescanning needs root and is left to the
//! operator; until then such a transfer is refused with a retryable answer.

use anyhow::{Result, anyhow, bail};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::fs::File;
use std::path::PathBuf;

use crate::disk::{DATA_MAGIC, DataSuperblock, MetaSuperblock, read_block_json};
use crate::io::{AlignedBuf, device_size, discard_cache, open_device, read_exact_at, write_all_at};
use crate::meta::{Extent, MetaError, ObjectMeta};

pub struct DataEngine {
    disks: HashMap<u32, File>,
    /// Whether transfers bypass the page cache.
    direct: bool,
}

impl DataEngine {
    /// Open the node's data devices and map each one onto its `disk_id` from the superblock,
    /// so a volume is found whichever device name it carries on this instance.
    pub fn open(meta: &MetaSuperblock, data_paths: &[PathBuf], direct: bool) -> Result<Self> {
        let mut disks = HashMap::new();
        for path in data_paths {
            let file = open_device(path, direct)?;
            let sb = read_block_json::<DataSuperblock>(&file, 0)?.ok_or_else(|| {
                anyhow!(
                    "data device {} is not initialized; run `s3cache init` first",
                    path.display()
                )
            })?;
            if sb.magic != DATA_MAGIC {
                bail!(
                    "{} is not an s3cache data device (magic {})",
                    path.display(),
                    sb.magic
                );
            }
            if sb.cluster_id != meta.cluster_id {
                bail!(
                    "data device {} belongs to cluster {} but the meta device is cluster {}",
                    path.display(),
                    sb.cluster_id,
                    meta.cluster_id
                );
            }
            // Nodes would disagree about where objects end, and read past them.
            if sb.alloc_unit != meta.alloc_unit {
                bail!(
                    "data device {} was initialized with a {} byte allocation unit, but the cluster uses {}",
                    path.display(),
                    sb.alloc_unit,
                    meta.alloc_unit
                );
            }
            if !meta
                .data_disks
                .iter()
                .any(|disk| disk.disk_id == sb.disk_id)
            {
                bail!(
                    "data device {} (disk_id {}) is not part of this cluster",
                    path.display(),
                    sb.disk_id
                );
            }
            if disks.insert(sb.disk_id, file).is_some() {
                bail!(
                    "disk_id {} is attached twice; second copy is {}",
                    sb.disk_id,
                    path.display()
                );
            }
        }
        let missing: Vec<u32> = meta
            .data_disks
            .iter()
            .map(|disk| disk.disk_id)
            .filter(|disk_id| !disks.contains_key(disk_id))
            .collect();
        if !missing.is_empty() {
            bail!("data disk(s) {missing:?} are not attached to this node");
        }
        Ok(Self { disks, direct })
    }

    /// Size of every data device as this host's kernel reports it right now, as
    /// `(disk_id, bytes)`.
    pub fn device_sizes(&self) -> Vec<(u32, u64)> {
        self.disks
            .iter()
            .map(|(disk_id, file)| (*disk_id, device_size(file).unwrap_or(0)))
            .collect()
    }

    fn disk(&self, disk_id: u32) -> Result<&File> {
        self.disks
            .get(&disk_id)
            .ok_or_else(|| anyhow!("unknown disk_id {disk_id}"))
    }

    /// Make sure this host's device reaches `[offset, offset + len)`.
    fn ensure_covers(
        &self,
        disk_id: u32,
        file: &File,
        key: &str,
        offset: u64,
        len: u64,
    ) -> Result<(), MetaError> {
        let needed = offset + len;
        let seen = device_size(file).map_err(MetaError::Internal)?;
        if seen >= needed {
            return Ok(());
        }
        Err(MetaError::Unavailable(format!(
            "data disk {disk_id} ends at byte {seen} on this node, but object '{key}' extends to byte {needed}; \
             the volume was probably grown and this host has not rescanned its device yet"
        )))
    }

    /// Write an object into its allocated extent, flush it, and return its SHA-256 ETag.
    ///
    /// Only the object's own blocks are transferred. Whatever its last allocation unit
    /// holds beyond them is never read back: reads stop at the object's size and are
    /// checked against its ETag.
    pub fn write_object(
        &self,
        key: &str,
        extent: &Extent,
        data: &[u8],
    ) -> Result<String, MetaError> {
        let file = self.disk(extent.disk_id).map_err(MetaError::Internal)?;
        // The tail of the last block is zero, so a block never mixes two objects.
        let mut buf = AlignedBuf::new(data.len());
        buf.as_mut_slice()[..data.len()].copy_from_slice(data);
        // Checked up front: beyond a block device the write would merely fail, and beyond
        // a short image file it would quietly extend the file.
        self.ensure_covers(extent.disk_id, file, key, extent.offset, buf.len() as u64)?;
        write_all_at(file, buf.as_slice(), extent.offset).map_err(io_error)?;
        // The object only becomes visible once its bytes are durable on the shared volume.
        file.sync_data().map_err(io_error)?;
        if !self.direct {
            discard_cache(file, extent.offset, buf.len() as u64);
        }
        Ok(etag_of(data))
    }

    /// Read an object back and verify it against its ETag.
    pub fn read_object(&self, meta: &ObjectMeta) -> Result<Vec<u8>, MetaError> {
        let file = self.disk(meta.disk_id).map_err(MetaError::Internal)?;
        if !self.direct {
            discard_cache(file, meta.offset, meta.alloc_len);
        }
        let mut buf = AlignedBuf::new(meta.size as usize);
        self.ensure_covers(meta.disk_id, file, &meta.key, meta.offset, buf.len() as u64)?;
        read_exact_at(file, buf.as_mut_slice(), meta.offset).map_err(io_error)?;
        // The transfer is padded to a whole block; only the object's own bytes are returned.
        let mut data = buf.into_vec();
        data.truncate(meta.size as usize);
        if etag_of(&data) != meta.etag {
            // A stale page from a buffered read, or an extent reused inside its grace period.
            return Err(MetaError::ChecksumMismatch(meta.key.clone()));
        }
        Ok(data)
    }
}

pub fn etag_of(data: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(data);
    hex::encode(hasher.finalize())
}

fn io_error(e: std::io::Error) -> MetaError {
    MetaError::Internal(e.into())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::io::align_up_to;

    /// A one-disk cluster whose data device is 1 MiB.
    fn cluster(dir: &tempfile::TempDir, alloc_unit: u64) -> (PathBuf, PathBuf, MetaSuperblock) {
        let meta = dir.path().join("meta.img");
        let data = dir.path().join("data.img");
        for path in [&meta, &data] {
            let file = File::options()
                .write(true)
                .create_new(true)
                .open(path)
                .unwrap();
            file.set_len(1 << 20).unwrap();
        }
        let sb = crate::disk::init_cluster(&meta, std::slice::from_ref(&data), false, alloc_unit)
            .unwrap();
        (meta, data, sb)
    }

    /// The object that occupies unit number `unit` of the first disk.
    fn object(sb: &MetaSuperblock, unit: u64, size: u64) -> ObjectMeta {
        let disk = &sb.data_disks[0];
        ObjectMeta {
            key: "k".to_string(),
            disk_id: disk.disk_id,
            offset: disk.data_offset + unit * sb.alloc_unit,
            size,
            alloc_len: align_up_to(size, sb.alloc_unit),
            etag: String::new(),
            version: 1,
            updated_ms: 0,
            atime_ms: 0,
        }
    }

    #[test]
    fn writes_and_reads_whole_blocks() {
        let dir = tempfile::TempDir::new().unwrap();
        let (_meta, data, sb) = cluster(&dir, 4096);
        let engine = DataEngine::open(&sb, std::slice::from_ref(&data), false).unwrap();

        // Not a multiple of the block size, to exercise the zero-padded tail.
        let body: Vec<u8> = (0..5000).map(|i| (i * 7 % 256) as u8).collect();
        let mut obj = object(&sb, 0, body.len() as u64);
        assert_eq!(obj.alloc_len, 8192);
        obj.etag = engine.write_object("k", &obj.extent(), &body).unwrap();
        assert_eq!(obj.etag, etag_of(&body));
        assert_eq!(engine.read_object(&obj).unwrap(), body);

        // A damaged extent must not be served silently.
        obj.etag = "0".repeat(64);
        assert!(
            matches!(
                engine.read_object(&obj),
                Err(MetaError::ChecksumMismatch(_))
            ),
            "a damaged extent must not be served silently"
        );

        // An empty object occupies one unit but transfers nothing.
        let mut empty = object(&sb, 1, 0);
        empty.etag = engine.write_object("empty", &empty.extent(), &[]).unwrap();
        assert_eq!(empty.etag, etag_of(&[]));
        assert_eq!(engine.read_object(&empty).unwrap(), Vec::<u8>::new());
    }

    #[test]
    fn large_units_transfer_only_what_the_object_needs() {
        let unit = 128 * 1024;
        let dir = tempfile::TempDir::new().unwrap();
        let (_meta, data, sb) = cluster(&dir, unit);
        assert_eq!(
            sb.data_disks[0].data_offset, unit,
            "unit 0 holds the superblock"
        );
        let engine = DataEngine::open(&sb, std::slice::from_ref(&data), false).unwrap();

        // Spans two units.
        let big: Vec<u8> = (0..200_000).map(|i| (i * 7 % 256) as u8).collect();
        let mut obj = object(&sb, 0, big.len() as u64);
        assert_eq!(obj.alloc_len, 2 * unit);
        obj.etag = engine.write_object("big", &obj.extent(), &big).unwrap();
        assert_eq!(engine.read_object(&obj).unwrap(), big);

        // Rounds up to a whole unit, yet the object next door is untouched by its write.
        let tiny: Vec<u8> = (0..100).map(|i| i as u8).collect();
        let mut small = object(&sb, 2, tiny.len() as u64);
        assert_eq!(small.alloc_len, unit);
        small.etag = engine
            .write_object("small", &small.extent(), &tiny)
            .unwrap();
        assert_eq!(engine.read_object(&small).unwrap(), tiny);
        assert_eq!(engine.read_object(&obj).unwrap(), big);
    }

    #[test]
    fn a_device_with_another_allocation_unit_is_refused() {
        let dir = tempfile::TempDir::new().unwrap();
        let (_meta, data, sb) = cluster(&dir, 64 * 1024);
        let mut other = sb.clone();
        other.alloc_unit = 128 * 1024;
        let err = DataEngine::open(&other, std::slice::from_ref(&data), false)
            .err()
            .expect("a device with another unit must be refused");
        let msg = format!("{err:#}");
        assert!(msg.contains("allocation unit"), "{msg}");
    }

    #[test]
    fn an_object_beyond_this_nodes_device_is_refused_with_a_reason() {
        const KIB: u64 = 1024;
        let dir = tempfile::TempDir::new().unwrap();
        let (_meta, data, sb) = cluster(&dir, 64 * KIB);
        // The cluster's device is 1 MiB; this node's copy of it stops at 512 KiB, as a host's
        // device does after the volume grew and before it rescanned.
        let short = dir.path().join("short.img");
        std::fs::copy(&data, &short).unwrap();
        File::options()
            .write(true)
            .open(&short)
            .unwrap()
            .set_len(512 * KIB)
            .unwrap();
        let engine = DataEngine::open(&sb, std::slice::from_ref(&short), false).unwrap();
        assert_eq!(engine.device_sizes(), [(1, 512 * KIB)]);

        // Unit 8 starts at 576 KiB.
        let far = object(&sb, 8, 5000);
        let err = engine.read_object(&far).unwrap_err();
        assert!(
            matches!(err, MetaError::Unavailable(ref msg) if msg.contains("has not rescanned")),
            "{err}"
        );
        let err = engine
            .write_object("far", &far.extent(), &[1, 2, 3])
            .unwrap_err();
        assert!(matches!(err, MetaError::Unavailable(_)), "{err}");
        assert_eq!(
            std::fs::metadata(&short).unwrap().len(),
            512 * KIB,
            "the refused write did not extend the file"
        );

        // Within reach of this node's device everything works as usual.
        let near = object(&sb, 1, 300);
        let etag = engine
            .write_object("near", &near.extent(), &[7u8; 300])
            .unwrap();
        assert_eq!(
            engine.read_object(&ObjectMeta { etag, ..near }).unwrap(),
            vec![7u8; 300]
        );
    }
}
