//! `redb::StorageBackend` implementation directly on a raw block device (or image file).
//!
//! No filesystem is required: `block 0` and `block 1` remain owned by `s3cache` for the meta
//! superblock and leader lease, `block 2` stores the logical length of the `redb` database,
//! and `block 3..end` hold the `redb` B-Tree pages. All I/O is routed through 4 KiB-aligned
//! buffers so the meta device can run with `O_DIRECT`.

use std::fs::File;
use std::io::{Error as IoError, ErrorKind};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use anyhow::{Result, bail};
use redb::{BackendError, StorageBackend};

use crate::io::{AlignedBuf, BLOCK_SIZE, IO_CHUNK, align_up, read_exact_at, write_all_at};

const HEADER_MAGIC: &[u8; 8] = b"S3REDB01";

/// Reads the backend has issued to the meta device since it was opened.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct IoCounters {
    pub reads: u64,
    pub bytes_read: u64,
}

#[derive(Debug, Default)]
pub struct IoStats {
    reads: AtomicU64,
    bytes_read: AtomicU64,
}

impl IoStats {
    pub fn snapshot(&self) -> IoCounters {
        IoCounters {
            reads: self.reads.load(Ordering::Relaxed),
            bytes_read: self.bytes_read.load(Ordering::Relaxed),
        }
    }
}

/// Raw block device (or image file) backing a `redb::Database`.
#[derive(Debug)]
pub struct BlockDeviceBackend {
    file: File,
    /// Byte offset of the 4 KiB header block storing `logical_len`.
    header_offset: u64,
    /// Byte offset where `redb` offset 0 begins.
    data_offset: u64,
    /// Maximum byte length available for `redb` (`device_size - data_offset`).
    max_len: u64,
    /// Current logical length of the `redb` database (0 on a freshly initialized device).
    logical_len: AtomicU64,
    /// Whether `logical_len` has changed since the last header flush.
    header_dirty: AtomicBool,
    /// Serializes read-modify-write on unaligned writes and header updates.
    io_lock: Mutex<()>,
    stats: Arc<IoStats>,
}

impl BlockDeviceBackend {
    /// Open the `redb` region on `file`, with the length header at `header_block` and
    /// `redb` data starting at `data_start_block` up to `device_size`.
    pub fn open(
        file: File,
        header_block: u64,
        data_start_block: u64,
        device_size: u64,
    ) -> Result<Self> {
        let header_offset = header_block * BLOCK_SIZE;
        let data_offset = data_start_block * BLOCK_SIZE;
        if device_size <= data_offset {
            bail!(
                "meta device ({device_size} bytes) is too small for redb data starting at {data_offset}"
            );
        }
        let max_len = (device_size - data_offset) / BLOCK_SIZE * BLOCK_SIZE;
        let logical_len = read_header(&file, header_offset)?;
        if logical_len > max_len {
            bail!("redb logical length ({logical_len}) exceeds meta device capacity ({max_len})");
        }
        Ok(Self {
            file,
            header_offset,
            data_offset,
            max_len,
            logical_len: AtomicU64::new(logical_len),
            header_dirty: AtomicBool::new(false),
            io_lock: Mutex::new(()),
            stats: Arc::default(),
        })
    }

    /// Current logical length of the `redb` database in bytes.
    pub fn logical_len(&self) -> u64 {
        self.logical_len.load(Ordering::Acquire)
    }

    /// A handle on the backend's read counters, which outlive the backend itself.
    pub fn counters(&self) -> Arc<IoStats> {
        Arc::clone(&self.stats)
    }

    fn flush_header(&self) -> Result<(), BackendError> {
        let len = self.logical_len.load(Ordering::Acquire);
        write_header(&self.file, self.header_offset, len).map_err(BackendError::Io)?;
        self.header_dirty.store(false, Ordering::Release);
        Ok(())
    }

    fn write_blocks(&self, offset: u64, data: &[u8]) -> Result<(), BackendError> {
        if data.is_empty() {
            return Ok(());
        }
        let end = offset
            .checked_add(data.len() as u64)
            .ok_or_else(|| IoError::new(ErrorKind::InvalidInput, "write offset overflow"))?;
        if end > self.max_len {
            return Err(IoError::new(
                ErrorKind::StorageFull,
                format!(
                    "redb write to [{offset}, {end}) exceeds meta device capacity {}",
                    self.max_len
                ),
            )
            .into());
        }

        let phys_start = self.data_offset + offset;
        let phys_end = self.data_offset + end;
        let aligned_start = phys_start & !(BLOCK_SIZE - 1);
        let aligned_end = align_up(phys_end);
        let aligned_len = (aligned_end - aligned_start) as usize;
        let head = (phys_start - aligned_start) as usize;

        if head == 0 && aligned_len == data.len() {
            // Fast path: 4 KiB-aligned write.
            let mut buf = AlignedBuf::new(data.len());
            buf.as_mut_slice().copy_from_slice(data);
            write_all_at(&self.file, buf.as_slice(), phys_start)?;
        } else {
            // Unaligned head or tail: read-modify-write the covering 4 KiB blocks.
            let _guard = self.io_lock.lock().unwrap();
            let mut buf = AlignedBuf::new(aligned_len);
            read_exact_at(&self.file, buf.as_mut_slice(), aligned_start)?;
            buf.as_mut_slice()[head..head + data.len()].copy_from_slice(data);
            write_all_at(&self.file, buf.as_slice(), aligned_start)?;
        }

        let prev = self.logical_len.fetch_max(end, Ordering::AcqRel);
        if end > prev {
            self.header_dirty.store(true, Ordering::Release);
        }
        Ok(())
    }
}

impl StorageBackend for BlockDeviceBackend {
    fn len(&self) -> Result<u64, BackendError> {
        Ok(self.logical_len.load(Ordering::Acquire))
    }

    fn read(&self, offset: u64, out: &mut [u8]) -> Result<(), BackendError> {
        if out.is_empty() {
            return Ok(());
        }
        let end = offset
            .checked_add(out.len() as u64)
            .ok_or_else(|| IoError::new(ErrorKind::InvalidInput, "read offset overflow"))?;
        let cur_len = self.logical_len.load(Ordering::Acquire);
        if end > cur_len {
            return Err(IoError::new(
                ErrorKind::UnexpectedEof,
                format!("redb read [{offset}, {end}) exceeds logical length {cur_len}"),
            )
            .into());
        }

        let phys_start = self.data_offset + offset;
        let aligned_start = phys_start & !(BLOCK_SIZE - 1);
        let head = (phys_start - aligned_start) as usize;
        let aligned_len = align_up((head + out.len()) as u64);

        let mut buf = AlignedBuf::new(aligned_len as usize);
        read_exact_at(&self.file, buf.as_mut_slice(), aligned_start)?;
        self.stats.reads.fetch_add(1, Ordering::Relaxed);
        self.stats
            .bytes_read
            .fetch_add(aligned_len, Ordering::Relaxed);
        out.copy_from_slice(&buf.as_slice()[head..head + out.len()]);
        Ok(())
    }

    fn set_len(&self, len: u64) -> Result<(), BackendError> {
        if len > self.max_len {
            return Err(IoError::new(
                ErrorKind::StorageFull,
                format!(
                    "redb set_len({len}) exceeds meta device capacity {}",
                    self.max_len
                ),
            )
            .into());
        }
        let old = self.logical_len.load(Ordering::Acquire);
        if len > old {
            // Zero-initialize the newly exposed range as required by `StorageBackend::set_len`.
            let zero = vec![0u8; IO_CHUNK];
            let mut cursor = old;
            while cursor < len {
                let n = ((len - cursor) as usize).min(IO_CHUNK);
                self.write_blocks(cursor, &zero[..n])?;
                cursor += n as u64;
            }
        }
        self.logical_len.store(len, Ordering::Release);
        self.header_dirty.store(true, Ordering::Release);
        let _guard = self.io_lock.lock().unwrap();
        self.flush_header()?;
        Ok(())
    }

    fn sync_data(&self) -> Result<(), BackendError> {
        self.file.sync_data()?;
        if self.header_dirty.load(Ordering::Acquire) {
            let _guard = self.io_lock.lock().unwrap();
            if self.header_dirty.load(Ordering::Acquire) {
                self.flush_header()?;
                self.file.sync_data()?;
            }
        }
        Ok(())
    }

    fn write(&self, offset: u64, data: &[u8]) -> Result<(), BackendError> {
        self.write_blocks(offset, data)
    }
}

fn read_header(file: &File, header_offset: u64) -> Result<u64> {
    let mut buf = AlignedBuf::new(BLOCK_SIZE as usize);
    read_exact_at(file, buf.as_mut_slice(), header_offset)?;
    let b = buf.as_slice();
    if b[0..8] == [0u8; 8] {
        return Ok(0);
    }
    if &b[0..8] != HEADER_MAGIC {
        bail!("corrupt redb header block: unexpected magic {:?}", &b[0..8]);
    }
    let expected_crc = u32::from_le_bytes(b[16..20].try_into().unwrap());
    let actual_crc = crc32fast::hash(&b[0..16]);
    if expected_crc != actual_crc {
        bail!(
            "corrupt redb header block: crc mismatch (expected {expected_crc:#x}, got {actual_crc:#x})"
        );
    }
    Ok(u64::from_le_bytes(b[8..16].try_into().unwrap()))
}

fn write_header(file: &File, header_offset: u64, logical_len: u64) -> Result<(), IoError> {
    let mut buf = AlignedBuf::new(BLOCK_SIZE as usize);
    let b = buf.as_mut_slice();
    b[0..8].copy_from_slice(HEADER_MAGIC);
    b[8..16].copy_from_slice(&logical_len.to_le_bytes());
    let crc = crc32fast::hash(&b[0..16]);
    b[16..20].copy_from_slice(&crc.to_le_bytes());
    write_all_at(file, buf.as_slice(), header_offset)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::io::{DIRECT_SUPPORTED, open_device};
    use redb::{Database, ReadableDatabase, ReadableTable, TableDefinition};
    use std::path::{Path, PathBuf};

    const T: TableDefinition<&str, u64> = TableDefinition::new("t");

    /// A sparse image file of `size` bytes holding a `redb` region from block 3 on.
    fn image(dir: &Path, name: &str, size: u64) -> PathBuf {
        let path = dir.join(name);
        File::options()
            .write(true)
            .create_new(true)
            .open(&path)
            .unwrap()
            .set_len(size)
            .unwrap();
        path
    }

    #[test]
    fn redb_roundtrips_over_block_device_backend() {
        let dir = tempfile::TempDir::new().unwrap();
        let path = image(dir.path(), "meta.img", 4 * 1024 * 1024);

        {
            let file = open_device(&path, DIRECT_SUPPORTED).unwrap();
            let backend = BlockDeviceBackend::open(file, 2, 3, 4 * 1024 * 1024).unwrap();
            assert_eq!(backend.len().unwrap(), 0);
            let db = Database::builder()
                .set_cache_size(1024 * 1024)
                .create_with_backend(backend)
                .unwrap();
            let wtx = db.begin_write().unwrap();
            {
                let mut t = wtx.open_table(T).unwrap();
                t.insert("alpha", 1).unwrap();
                t.insert("beta", 2).unwrap();
            }
            wtx.commit().unwrap();
        }

        // Reopen from the same device and verify persistence.
        {
            let file = open_device(&path, DIRECT_SUPPORTED).unwrap();
            let backend = BlockDeviceBackend::open(file, 2, 3, 4 * 1024 * 1024).unwrap();
            assert!(backend.len().unwrap() > 0);
            let db = Database::builder()
                .set_cache_size(1024 * 1024)
                .create_with_backend(backend)
                .unwrap();
            let rtx = db.begin_read().unwrap();
            let t = rtx.open_table(T).unwrap();
            assert_eq!(t.get("alpha").unwrap().unwrap().value(), 1);
            assert_eq!(t.get("beta").unwrap().unwrap().value(), 2);
        }
    }

    #[test]
    fn unaligned_rw_eof_storage_full_and_corrupt_header_are_handled() {
        let dir = tempfile::TempDir::new().unwrap();
        let path = image(dir.path(), "meta.img", 64 * 1024); // 16 blocks: data starts at 3 -> max_len = 13 * 4096
        let size = 64 * 1024;
        let file = open_device(&path, DIRECT_SUPPORTED).unwrap();
        let backend = BlockDeviceBackend::open(file, 2, 3, size).unwrap();
        let max_len = 13 * BLOCK_SIZE;

        // Unaligned write crossing a 4 KiB block boundary (triggers read-modify-write).
        let payload: Vec<u8> = (0..5000).map(|i| (i * 13 % 251) as u8).collect();
        backend.write(13, &payload).unwrap();
        backend.sync_data().unwrap();
        assert_eq!(backend.len().unwrap(), 5013);

        let mut read_back = vec![0u8; 5000];
        backend.read(13, &mut read_back).unwrap();
        assert_eq!(read_back, payload);

        // Reading past logical_len returns UnexpectedEof.
        let mut past = vec![0u8; 16];
        let err = backend.read(5010, &mut past).unwrap_err();
        assert!(
            matches!(err, BackendError::Io(ref e) if e.kind() == ErrorKind::UnexpectedEof),
            "{err:?}"
        );

        // set_len / write past physical capacity returns StorageFull.
        let err = backend.set_len(max_len + 1).unwrap_err();
        assert!(
            matches!(err, BackendError::Io(ref e) if e.kind() == ErrorKind::StorageFull),
            "{err:?}"
        );
        let err = backend.write(max_len - 4, &[1u8; 8]).unwrap_err();
        assert!(
            matches!(err, BackendError::Io(ref e) if e.kind() == ErrorKind::StorageFull),
            "{err:?}"
        );
        drop(backend);

        // Corrupting the header block's CRC must be refused on open.
        {
            let raw = File::options().read(true).write(true).open(&path).unwrap();
            let mut hdr = AlignedBuf::new(BLOCK_SIZE as usize);
            read_exact_at(&raw, hdr.as_mut_slice(), 2 * BLOCK_SIZE).unwrap();
            hdr.as_mut_slice()[18] ^= 0xff;
            write_all_at(&raw, hdr.as_slice(), 2 * BLOCK_SIZE).unwrap();
            raw.sync_data().unwrap();
        }
        let file = open_device(&path, DIRECT_SUPPORTED).unwrap();
        let err = BlockDeviceBackend::open(file, 2, 3, size).unwrap_err();
        assert!(format!("{err:#}").contains("crc mismatch"), "{err:#}");
    }
}
