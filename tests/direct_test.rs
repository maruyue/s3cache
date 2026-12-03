#![cfg(target_os = "linux")]
//! Proof, on the platform that has O_DIRECT, that the data path really keeps the kernel's
//! page cache out of the picture. `mincore(2)` says whether a file page is resident, so
//! the same object is accessed both ways and the cache is inspected after each access.
//!
//! This matters because the page cache is per host: on a Multi-Attach volume another
//! instance's writes never invalidate it, and an extent is reused as soon as its grace
//! period ends. A cached page is therefore a stale object waiting to be served.

use s3cache::data::DataEngine;
use s3cache::disk::{DEFAULT_ALLOC_UNIT, MetaSuperblock, init_cluster};
use s3cache::io::{BLOCK_SIZE, align_up_to, discard_cache, open_device};
use s3cache::meta::ObjectMeta;
use std::fs::File;
use std::os::fd::AsRawFd;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use tempfile::TempDir;

/// Directory under `/sys/dev/block` for the block device behind `file`.
fn block_device_sysfs(file: &File) -> PathBuf {
    let rdev = file.metadata().unwrap().rdev();
    assert_ne!(rdev, 0, "not a block device");
    // The kernel's encoding: 12 bits of major, then 20 bits of minor, split around it.
    let major = ((rdev >> 8) & 0xfff) | ((rdev >> 32) & !0xfff);
    let minor = (rdev & 0xff) | ((rdev >> 12) & !0xff);
    PathBuf::from(format!("/sys/dev/block/{major}:{minor}"))
}

/// Is the page holding block number `block` of `file` resident in the page cache?
fn block_cached(file: &File, block: u64) -> bool {
    let len = BLOCK_SIZE as usize;
    let offset = block * BLOCK_SIZE;
    // SAFETY: the mapping is read-only and never dereferenced; mincore only inspects it.
    unsafe {
        let map = libc::mmap(
            std::ptr::null_mut(),
            len,
            libc::PROT_READ,
            libc::MAP_SHARED,
            file.as_raw_fd(),
            offset as libc::off_t,
        );
        assert_ne!(
            map,
            libc::MAP_FAILED,
            "mmap failed: {}",
            std::io::Error::last_os_error()
        );
        let mut vector: u8 = 0;
        let rc = libc::mincore(map, len, &mut vector);
        let resident = vector & 1 == 1;
        libc::munmap(map, len);
        assert_eq!(rc, 0, "mincore failed: {}", std::io::Error::last_os_error());
        resident
    }
}

fn object(sb: &MetaSuperblock, size: u64) -> ObjectMeta {
    let disk = &sb.data_disks[0];
    ObjectMeta {
        key: "k".to_string(),
        disk_id: disk.disk_id,
        offset: disk.data_offset,
        size,
        alloc_len: align_up_to(size, sb.alloc_unit),
        etag: String::new(),
        version: 1,
        updated_ms: 0,
        atime_ms: 0,
    }
}

#[test]
fn direct_io_leaves_the_page_cache_untouched() {
    let dir = TempDir::new().unwrap();
    let meta = dir.path().join("meta.img");
    let data = dir.path().join("data.img");
    for (path, bytes) in [(&meta, 1u64 << 20), (&data, 4u64 << 20)] {
        let file = File::options()
            .write(true)
            .create_new(true)
            .open(path)
            .unwrap();
        file.set_len(bytes).unwrap();
    }
    let sb = init_cluster(
        &meta,
        std::slice::from_ref(&data),
        false,
        DEFAULT_ALLOC_UNIT,
    )
    .unwrap();

    // `init` goes through the page cache, so start from a provably cold file.
    let onlooker = open_device(&data, false).unwrap();
    discard_cache(&onlooker, 0, 4 << 20);
    let mut obj = object(&sb, 5000);
    let block = obj.offset / BLOCK_SIZE;
    assert!(
        !block_cached(&onlooker, block),
        "precondition: the extent's page starts uncached"
    );

    // Not a multiple of the block size, to exercise the zero-padded tail of the transfer.
    let body: Vec<u8> = (0..5000).map(|i| (i * 7 % 256) as u8).collect();
    let direct = DataEngine::open(&sb, std::slice::from_ref(&data), true).unwrap();
    obj.etag = direct.write_object("k", &obj.extent(), &body).unwrap();
    assert!(
        !block_cached(&onlooker, block),
        "an O_DIRECT write leaves nothing in the cache"
    );

    assert_eq!(direct.read_object(&obj).unwrap(), body);
    assert!(
        !block_cached(&onlooker, block),
        "an O_DIRECT read does not fill the cache"
    );

    // The same access without O_DIRECT is exactly the hazard: from now on this host would
    // serve the cached page even after another host wrote a new object into this extent.
    let buffered = DataEngine::open(&sb, &[data], false).unwrap();
    assert_eq!(buffered.read_object(&obj).unwrap(), body);
    assert!(
        block_cached(&onlooker, block),
        "a buffered read does fill the cache"
    );

    // Dropping the cached pages is only a mitigation for buffered mode, and it works
    // for clean pages: the read above flushed and left them clean.
    discard_cache(&onlooker, 0, 4 << 20);
    assert!(
        !block_cached(&onlooker, block),
        "posix_fadvise(DONTNEED) evicts clean pages"
    );
}

#[test]
fn o_direct_is_refused_with_a_clear_error_where_it_is_unsupported() {
    // Depending on the kernel, tmpfs either implements O_DIRECT or rejects it at I/O time
    // after accepting the open. The probe exists for the second case; when this kernel
    // implements it there is nothing to refuse, and the rest of the suite covers that path.
    let dir = tempfile::TempDir::new_in("/dev/shm").unwrap();
    let path = dir.path().join("device.img");
    let file = File::options()
        .write(true)
        .create_new(true)
        .open(&path)
        .unwrap();
    file.set_len(1 << 20).unwrap();

    let Err(err) = open_device(&path, true) else {
        return;
    };
    let msg = format!("{err:#}");
    assert!(msg.contains("O_DIRECT is not supported"), "{msg}");
    assert!(msg.contains("--direct false"), "{msg}");

    // The same file is usable with buffered I/O.
    open_device(&path, false).unwrap();
}

/// Opt-in, and it needs root. `S3CACHE_TEST_BLOCK_DEVICE` must be a loop device and
/// `S3CACHE_TEST_BACKING_FILE` the file it is backed by; everything on that device is
/// overwritten. It is the only way to exercise what tells a real block device from an
/// image file: the size ioctl and O_DIRECT.
#[test]
#[ignore]
fn a_block_device_reports_the_size_the_kernel_has_adopted() {
    const KIB: u64 = 1024;
    const MIB: u64 = 1024 * KIB;
    let device = PathBuf::from(
        std::env::var("S3CACHE_TEST_BLOCK_DEVICE")
            .expect("set S3CACHE_TEST_BLOCK_DEVICE to a loop device"),
    );
    let backing = PathBuf::from(
        std::env::var("S3CACHE_TEST_BACKING_FILE")
            .expect("set S3CACHE_TEST_BACKING_FILE to that loop device's backing file"),
    );

    // Refuse to touch anything but the loop device over the given file.
    let file = open_device(&device, true).unwrap();
    let sysfs = block_device_sysfs(&file);
    let linked =
        std::fs::read_to_string(sysfs.join("loop/backing_file")).expect("not a loop device");
    assert_eq!(
        Path::new(linked.trim()),
        backing,
        "the device is not backed by the given file"
    );

    let dir = TempDir::new().unwrap();
    let meta = dir.path().join("meta.img");
    File::options()
        .write(true)
        .create_new(true)
        .open(&meta)
        .unwrap()
        .set_len(MIB)
        .unwrap();
    let sb = init_cluster(&meta, std::slice::from_ref(&device), false, 64 * KIB).unwrap();
    let engine = DataEngine::open(&sb, std::slice::from_ref(&device), true).unwrap();
    let initial = sb.data_disks[0].total_size;
    assert!(
        initial >= 2 * MIB,
        "the backing file should be at least 2 MiB"
    );
    assert_eq!(engine.device_sizes(), [(1, initial)]);

    // O_DIRECT on a real block device.
    let body: Vec<u8> = (0..5000).map(|i| (i * 7 % 256) as u8).collect();
    let mut obj = object(&sb, body.len() as u64);
    obj.etag = engine.write_object("k", &obj.extent(), &body).unwrap();
    assert_eq!(engine.read_object(&obj).unwrap(), body);

    // The backing file grows. The kernel keeps reporting the old size until asked to look.
    let grown = initial + 2 * MIB;
    File::options()
        .write(true)
        .open(&backing)
        .unwrap()
        .set_len(grown)
        .unwrap();
    assert_eq!(
        engine.device_sizes(),
        [(1, initial)],
        "a grown device is invisible without a rescan"
    );

    // The node does not rescan the device itself: that needs root, so it is left to the
    // operator. Until then, what lies beyond the old end is refused rather than failed.
    let far = ObjectMeta {
        key: "far".to_string(),
        offset: initial,
        ..object(&sb, body.len() as u64)
    };
    let err = engine
        .write_object("far", &far.extent(), &body)
        .unwrap_err();
    assert!(
        matches!(err, s3cache::meta::MetaError::Unavailable(ref msg) if msg.contains("has not rescanned")),
        "{err:?}"
    );
    assert_eq!(engine.device_sizes(), [(1, initial)]);

    // What the operator does on a real volume (`echo 1 > .../device/rescan`) is, for a loop
    // device, `LOOP_SET_CAPACITY`: the kernel re-reads the backing file's size.
    const LOOP_SET_CAPACITY: libc::c_ulong = 0x4C07;
    let rc = unsafe { libc::ioctl(file.as_raw_fd(), LOOP_SET_CAPACITY, 0u64) };
    assert_eq!(rc, 0, "LOOP_SET_CAPACITY needs root");
    assert_eq!(
        engine.device_sizes(),
        [(1, grown)],
        "the growth is visible after the rescan"
    );

    // Now the same write goes through.
    let etag = engine.write_object("far", &far.extent(), &body).unwrap();
    assert_eq!(
        engine.read_object(&ObjectMeta { etag, ..far }).unwrap(),
        body
    );
    assert_eq!(
        engine.read_object(&obj).unwrap(),
        body,
        "what was there before is unchanged"
    );
}
