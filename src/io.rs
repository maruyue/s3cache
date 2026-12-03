//! Aligned block I/O shared by the meta and data devices.
//!
//! Every transfer uses a 4KiB-aligned buffer at a 4KiB-aligned offset with a 4KiB-multiple
//! length. That lets the devices be opened with `O_DIRECT` on Linux, so no node ever reads a
//! stale page out of its local page cache: every read reaches the shared volume.

use anyhow::{Context, Result};
use std::fs::{File, OpenOptions};
use std::io;
use std::os::unix::fs::FileExt;
use std::path::Path;

/// I/O block: the unit of every transfer and of the meta device's structures. Space on
/// the data devices is also handed out in whole blocks, but usually in larger units.
pub const BLOCK_SIZE: u64 = 4096;
/// Upper bound on the bytes issued per `pread`/`pwrite` when transferring large ranges.
pub const IO_CHUNK: usize = 1 << 20;

/// Whether this platform offers `O_DIRECT`.
pub const DIRECT_SUPPORTED: bool = cfg!(target_os = "linux");

/// Round `n` up to a whole number of `unit`s; a zero-length object still takes one unit.
pub fn align_up_to(n: u64, unit: u64) -> u64 {
    debug_assert!(unit > 0);
    n.max(1).div_ceil(unit) * unit
}

/// Round `n` up to one I/O block.
pub fn align_up(n: u64) -> u64 {
    align_up_to(n, BLOCK_SIZE)
}

/// Parse a byte count written as a plain number or with a binary `K`, `M` or `G` suffix:
/// `65536`, `64K`, `128KiB`.
pub fn parse_size(text: &str) -> Result<u64> {
    let text = text.trim();
    let number = text.trim_end_matches(['i', 'I', 'b', 'B']);
    let multiplier = match number.as_bytes().last() {
        Some(b'k') | Some(b'K') => 1u64 << 10,
        Some(b'm') | Some(b'M') => 1u64 << 20,
        Some(b'g') | Some(b'G') => 1u64 << 30,
        _ => 1,
    };
    let digits = number
        .strip_suffix(['k', 'K', 'm', 'M', 'g', 'G'])
        .unwrap_or(number);
    let value: u64 = digits
        .trim()
        .parse()
        .with_context(|| format!("invalid size {text:?}"))?;
    value
        .checked_mul(multiplier)
        .with_context(|| format!("size {text:?} is out of range"))
}

/// A heap buffer whose data region starts on a 4KiB boundary and whose length is a multiple
/// of 4KiB, as `O_DIRECT` transfers require.
#[derive(Debug)]
pub struct AlignedBuf {
    v: Vec<u8>,
    off: usize,
    len: usize,
}

impl AlignedBuf {
    /// Zero-filled buffer of at least `len` bytes, rounded up to a whole block.
    pub fn new(len: usize) -> Self {
        let cap = len.div_ceil(BLOCK_SIZE as usize) * BLOCK_SIZE as usize;
        // One block of slack guarantees an aligned start somewhere inside the allocation.
        let mut v = vec![0u8; cap + BLOCK_SIZE as usize];
        let off = v.as_mut_ptr().align_offset(BLOCK_SIZE as usize);
        assert!(
            off <= BLOCK_SIZE as usize,
            "unable to align buffer to {BLOCK_SIZE} bytes"
        );
        Self { v, off, len: cap }
    }

    /// Length of the data region, always a multiple of the block size.
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn as_slice(&self) -> &[u8] {
        &self.v[self.off..self.off + self.len]
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        let off = self.off;
        &mut self.v[off..off + self.len]
    }

    /// Move the data to the front of the allocation and drop the block padding.
    pub fn into_vec(mut self) -> Vec<u8> {
        let off = self.off;
        if off != 0 {
            self.v.copy_within(off..off + self.len, 0);
        }
        self.v.truncate(self.len);
        self.v
    }
}

/// Open a device or image file for shared raw access.
pub fn open_device(path: &Path, direct: bool) -> Result<File> {
    let mut opts = OpenOptions::new();
    opts.read(true).write(true);
    if direct {
        std::os::unix::fs::OpenOptionsExt::custom_flags(&mut opts, libc::O_DIRECT);
    }
    let file = opts
        .open(path)
        .with_context(|| format!("failed to open {}", path.display()))?;

    if direct {
        // Filesystems that reject O_DIRECT (e.g. tmpfs) accept the open and fail the first I/O.
        let mut probe = AlignedBuf::new(BLOCK_SIZE as usize);
        if let Err(e) = file.read_at(probe.as_mut_slice(), 0) {
            anyhow::bail!(
                "O_DIRECT is not supported on {} ({e}); rerun with --direct false",
                path.display()
            );
        }
    }
    Ok(file)
}

/// `BLKGETSIZE64`, i.e. `_IOR(0x12, 114, size_t)`. The `libc` crate does not export it.
const BLKGETSIZE64: libc::c_ulong = 0x8008_1272;

/// Size in bytes of an open regular file or block device, as this process's kernel
/// reports it right now.
pub fn device_size(file: &File) -> Result<u64> {
    let mut size: u64 = 0;
    // Block devices report a length of 0 through stat(2); ask the driver instead.
    let fd = std::os::fd::AsRawFd::as_raw_fd(file);
    let rc = unsafe { libc::ioctl(fd, BLKGETSIZE64, &mut size) };
    if rc == 0 {
        return Ok(size);
    }
    Ok(file.metadata()?.len())
}

fn check_aligned(buf: &[u8], offset: u64) {
    debug_assert!(
        offset.is_multiple_of(BLOCK_SIZE)
            && buf.len().is_multiple_of(BLOCK_SIZE as usize)
            && (buf.as_ptr() as usize).is_multiple_of(BLOCK_SIZE as usize),
        "unaligned block transfer at offset {offset}"
    );
}

/// Write the whole aligned buffer at a block-aligned offset.
pub fn write_all_at(file: &File, buf: &[u8], offset: u64) -> io::Result<()> {
    check_aligned(buf, offset);
    let mut done = 0;
    while done < buf.len() {
        let end = (done + IO_CHUNK).min(buf.len());
        write_chunk(file, &buf[done..end], offset + done as u64)?;
        done = end;
    }
    Ok(())
}

fn write_chunk(file: &File, buf: &[u8], offset: u64) -> io::Result<()> {
    let mut done = 0;
    while done < buf.len() {
        match file.write_at(&buf[done..], offset + done as u64) {
            Ok(0) => {
                return Err(io::Error::new(
                    io::ErrorKind::WriteZero,
                    format!("write returned 0 bytes at offset {offset}"),
                ));
            }
            // A partial O_DIRECT transfer that is not block-aligned cannot be resumed in place.
            Ok(n) if n % BLOCK_SIZE as usize != 0 && done + n < buf.len() => {
                return Err(io::Error::other(format!(
                    "short unaligned write of {n} bytes at offset {}",
                    offset + done as u64
                )));
            }
            Ok(n) => done += n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

/// Read into the whole aligned buffer at a block-aligned offset.
pub fn read_exact_at(file: &File, mut buf: &mut [u8], mut offset: u64) -> io::Result<()> {
    check_aligned(buf, offset);
    while !buf.is_empty() {
        let end = IO_CHUNK.min(buf.len());
        read_chunk(file, &mut buf[..end], offset)?;
        buf = &mut buf[end..];
        offset += end as u64;
    }
    Ok(())
}

fn read_chunk(file: &File, buf: &mut [u8], offset: u64) -> io::Result<()> {
    let mut done = 0;
    while done < buf.len() {
        match file.read_at(&mut buf[done..], offset + done as u64) {
            Ok(0) => {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    format!("unexpected end of data at offset {offset}"),
                ));
            }
            Ok(n) if n % BLOCK_SIZE as usize != 0 && done + n < buf.len() => {
                return Err(io::Error::other(format!(
                    "short unaligned read of {n} bytes at offset {}",
                    offset + done as u64
                )));
            }
            Ok(n) => done += n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

/// Read one block-aligned range into a fresh buffer.
pub fn read_range(file: &File, offset: u64, len: usize) -> Result<AlignedBuf> {
    let mut buf = AlignedBuf::new(len);
    read_exact_at(file, buf.as_mut_slice(), offset)?;
    Ok(buf)
}

/// Drop cached pages covering `[offset, offset + len)` in buffered mode.
///
/// Best effort only: without O_DIRECT another host's writes do not invalidate this host's
/// page cache, so this narrows the staleness window but cannot close it.
pub fn discard_cache(file: &File, offset: u64, len: u64) {
    let fd = std::os::fd::AsRawFd::as_raw_fd(file);
    // Only a hint: the kernel drops what is clean and keeps the rest.
    let _ = unsafe {
        libc::posix_fadvise(
            fd,
            offset as libc::off_t,
            len as libc::off_t,
            libc::POSIX_FADV_DONTNEED,
        )
    };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aligned_buf_is_aligned_and_padded() {
        for len in [0, 1, 4095, 4096, 4097, 3 * 4096 + 5] {
            let buf = AlignedBuf::new(len);
            let total = {
                let slice = buf.as_slice();
                assert_eq!(slice.len() % 4096, 0);
                assert!(slice.len() >= len);
                assert_eq!(slice.as_ptr() as usize % 4096, 0);
                assert!(slice.iter().all(|&b| b == 0));
                slice.len()
            };
            assert_eq!(buf.into_vec().len(), total);
        }
    }

    #[test]
    fn into_vec_keeps_data() {
        let mut buf = AlignedBuf::new(5000);
        let slice = buf.as_mut_slice();
        slice[..5000].copy_from_slice(&vec![7u8; 5000]);
        let v = buf.into_vec();
        assert_eq!(v.len(), 8192);
        assert!(v[..5000].iter().all(|&b| b == 7));
        assert!(v[5000..].iter().all(|&b| b == 0));
    }

    #[test]
    fn align_up_rounds_to_one_block_minimum() {
        assert_eq!(align_up(0), 4096);
        assert_eq!(align_up(1), 4096);
        assert_eq!(align_up(4096), 4096);
        assert_eq!(align_up(4097), 8192);
    }

    #[test]
    fn align_up_to_rounds_to_any_unit() {
        assert_eq!(align_up_to(0, 64 * 1024), 64 * 1024);
        assert_eq!(align_up_to(60_000, 64 * 1024), 64 * 1024);
        assert_eq!(align_up_to(200_000, 128 * 1024), 256 * 1024);
        assert_eq!(align_up_to(64 * 1024, 64 * 1024), 64 * 1024);
    }

    #[test]
    fn sizes_parse_with_or_without_a_suffix() {
        for (text, bytes) in [
            ("4096", 4096),
            ("64K", 65536),
            ("64k", 65536),
            ("128KiB", 131072),
            ("1M", 1 << 20),
            (" 2 G ", 2 << 30),
            ("64 KB", 65536),
        ] {
            assert_eq!(parse_size(text).unwrap(), bytes, "{text:?}");
        }
        for bad in ["", "K", "abc", "64X", "64KX"] {
            assert!(parse_size(bad).is_err(), "{bad:?} must not parse");
        }
    }
}
