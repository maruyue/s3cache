//! Benchmarks of the metadata store on raw devices. None of them runs by default: each
//! fills a store with millions of objects first.
//!
//! ```text
//! cargo test --release --locked --test bench -- --ignored --nocapture takeover
//! S3C_SCALE_MILLIONS=1 cargo test --release --locked --test bench -- --ignored --nocapture millions
//! ```

use s3cache::disk::init_cluster;
use s3cache::io::{BLOCK_SIZE, DIRECT_SUPPORTED};
use s3cache::meta::{
    CasCondition, DEFAULT_SLAB_SIZE, MetaOptions, MetaStore, WriteOp, WriteOutcome,
};
use std::path::{Path, PathBuf};
use tempfile::TempDir;

const MIB: u64 = 1024 * 1024;

fn image(dir: &TempDir, name: &str, bytes: u64) -> PathBuf {
    let path = dir.path().join(name);
    let file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create_new(true)
        .open(&path)
        .unwrap();
    file.set_len(bytes).unwrap();
    path
}

fn options() -> MetaOptions {
    MetaOptions {
        direct: DIRECT_SUPPORTED,
        gc_grace_ms: 60_000,
        pending_ttl_ms: 60_000,
        high_watermark: 0.9,
        low_watermark: 0.8,
        slab_size: DEFAULT_SLAB_SIZE,
        meta_cache_bytes: 8 * MIB as usize,
    }
}

/// Resident set size of this process, as Linux reports it.
fn resident() -> String {
    std::fs::read_to_string("/proc/self/status")
        .unwrap()
        .lines()
        .find(|line| line.starts_with("VmRSS:"))
        .unwrap()
        .trim()
        .to_string()
}

/// Bytes of the meta device the `redb` database occupies, from its header block.
fn redb_bytes(meta: &Path) -> u64 {
    use std::os::unix::fs::FileExt;

    let file = std::fs::OpenOptions::new().read(true).open(meta).unwrap();
    let mut block = [0u8; BLOCK_SIZE as usize];
    file.read_exact_at(&mut block, 2 * BLOCK_SIZE).unwrap();
    u64::from_le_bytes(block[8..16].try_into().unwrap())
}

/// Not run by default. Builds a metadata store the size of a full 1 TiB data device made of
/// 4 MiB slabs (one large object per slab) and measures how long a new leader takes to open
/// it, and how much it has to read to do so. Run with
/// `cargo test --release -- --ignored --nocapture takeover`.
#[test]
#[ignore]
fn takeover_time_for_a_full_one_tib_device() {
    const UNIT: u64 = 64 * 1024;
    const SLAB: u64 = 4 * MIB;
    const SLABS: u64 = 256 * 1024;
    let dir = TempDir::new().unwrap();
    let meta = image(&dir, "meta.img", 4 * 1024 * MIB);
    let data = image(&dir, "data.img", UNIT + SLABS * SLAB);
    init_cluster(&meta, std::slice::from_ref(&data), false, UNIT).unwrap();
    let full = MetaOptions {
        slab_size: SLAB,
        meta_cache_bytes: 64 * MIB as usize,
        // Eviction off: the device is filled to the brim and everything must stay live.
        high_watermark: 1.0,
        low_watermark: 1.0,
        ..options()
    };

    let mut store = MetaStore::open_and_replay(&meta, full.clone()).unwrap();
    assert_eq!(store.stats().capacity_bytes, SLABS * SLAB);
    let mut batch: Vec<(String, u64)> = Vec::with_capacity(256);
    let started = std::time::Instant::now();
    let mut last = started;
    for i in 0..SLABS {
        // 2 MiB + 1 is "large": it takes a whole 4 MiB slab of its own.
        let alloc = store.alloc(2 * MIB + 1).unwrap();
        assert_eq!(alloc.alloc_len, SLAB);
        batch.push((format!("obj-{i:09}"), alloc.alloc_id));
        if batch.len() == 256 {
            let ops = batch
                .drain(..)
                .map(|(key, alloc_id)| s3cache::meta::WriteOp::Commit {
                    key,
                    alloc_id,
                    size: 2 * MIB + 1,
                    etag: String::new(),
                    cas: CasCondition::None,
                })
                .collect();
            for outcome in store.apply_write_batch(ops) {
                assert!(matches!(
                    outcome,
                    s3cache::meta::WriteOutcome::Committed(Ok(_))
                ));
            }
        }
        if i % 65_536 == 65_535 {
            let now = std::time::Instant::now();
            println!(
                "{} objects in {:?} (last 65536: {:?})",
                i + 1,
                now - started,
                now - last
            );
            last = now;
        }
    }
    drop(store);

    for round in 0..3 {
        let started = std::time::Instant::now();
        let store = MetaStore::open_and_replay(&meta, full.clone()).unwrap();
        let open = started.elapsed();
        let stats = store.stats();
        assert_eq!(stats.object_count, SLABS);
        assert_eq!(stats.free_bytes, 0);
        let io = store.io_counters();
        println!(
            "takeover round {round}: open_and_replay {open:?}; {} reads of {} KiB; {}",
            io.reads,
            io.bytes_read / 1024,
            resident(),
        );
    }
}

/// Not run by default. Fills a store with four million small objects with keys and ETags of
/// a realistic length, and measures what grows with the object count: the metadata bytes
/// per object, the time batches take while the tree outgrows its page cache, what one
/// lookup reads from the device, how long overwrites of random keys take, and how long a
/// new leader takes. Run with `cargo test --release -- --ignored --nocapture millions`.
#[test]
#[ignore]
fn millions_of_small_objects() {
    const UNIT: u64 = 64 * 1024;
    const BATCH: usize = 256;
    const REPORT_EVERY: usize = 512 * 1024;
    // `S3C_SCALE_MILLIONS` sets how many million objects to write; four by default.
    let millions: u64 = std::env::var("S3C_SCALE_MILLIONS")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(4);
    let objects = (millions * 1024 * 1024) as usize;
    let dir = TempDir::new().unwrap();
    let meta = image(&dir, "meta.img", 64 * 1024 * MIB);
    // Ten percent spare: an overwrite takes new space before the old one is given back.
    let units = objects + objects / 10;
    let data = image(&dir, "data.img", UNIT + units as u64 * UNIT);
    init_cluster(&meta, std::slice::from_ref(&data), false, UNIT).unwrap();
    let opts = MetaOptions {
        meta_cache_bytes: 64 * MIB as usize,
        // Eviction off: everything has to stay.
        high_watermark: 1.0,
        low_watermark: 1.0,
        ..options()
    };
    let key = |i: usize| format!("reports/2026/12/daily/part-{i:09}.jsonl");
    let etag = |i: usize| {
        let h = (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        format!("{h:016x}{:016x}", h.rotate_left(17))
    };

    let mut store = MetaStore::open_and_replay(&meta, opts.clone()).unwrap();
    let started = std::time::Instant::now();
    let mut last = started;
    for first in (0..objects).step_by(BATCH) {
        let mut ops = Vec::with_capacity(BATCH);
        for i in first..first + BATCH {
            let alloc = store.alloc(100).unwrap();
            ops.push(WriteOp::Commit {
                key: key(i),
                alloc_id: alloc.alloc_id,
                size: 100,
                etag: etag(i),
                cas: CasCondition::None,
            });
        }
        for outcome in store.apply_write_batch(ops) {
            assert!(
                matches!(outcome, WriteOutcome::Committed(Ok(_))),
                "{outcome:?}"
            );
        }
        if (first + BATCH).is_multiple_of(REPORT_EVERY) {
            let now = std::time::Instant::now();
            let io = store.io_counters();
            let batches = (REPORT_EVERY / BATCH) as f64;
            println!(
                "{} objects in {:?}: last {REPORT_EVERY} in {:?}, {:.2} ms per batch of {BATCH}; \
                 {} device reads of {} MiB so far; {}",
                first + BATCH,
                now - started,
                now - last,
                (now - last).as_secs_f64() * 1000.0 / batches,
                io.reads,
                io.bytes_read / MIB,
                resident(),
            );
            last = now;
        }
    }
    drop(store);
    let bytes = redb_bytes(&meta);
    println!(
        "metadata for {objects} objects: {} MiB, {} bytes per object",
        bytes / MIB,
        bytes / objects as u64
    );

    for round in 0..3 {
        let started = std::time::Instant::now();
        let store = MetaStore::open_and_replay(&meta, opts.clone()).unwrap();
        let open = started.elapsed();
        let stats = store.stats();
        assert_eq!(stats.object_count, objects as u64);
        let io = store.io_counters();
        println!(
            "takeover round {round}: {open:?}; {} reads of {} KiB; {}",
            io.reads,
            io.bytes_read / 1024,
            resident()
        );
    }

    let mut store = MetaStore::open_and_replay(&meta, opts.clone()).unwrap();
    let reader = store.reader();
    let mut state = 0x1234_5678_9ABC_DEF0u64;
    let mut next = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        (state >> 33) as usize % objects
    };
    let sample: Vec<usize> = (0..4000).map(|_| next()).collect();
    let lookups = |label: &str| {
        let before = store.io_counters();
        let started = std::time::Instant::now();
        let mut found = 0;
        for &i in &sample {
            if reader.get(&key(i)).is_ok() {
                found += 1;
            }
        }
        let elapsed = started.elapsed();
        let after = store.io_counters();
        println!(
            "{label} lookups: {found} of {} in {elapsed:?}, {:.1} us each; {:.2} device reads per lookup; {}",
            sample.len(),
            elapsed.as_secs_f64() * 1e6 / sample.len() as f64,
            (after.reads - before.reads) as f64 / sample.len() as f64,
            resident()
        );
    };
    lookups("cold");
    lookups("warm");
    lookups("warm again");

    // Overwriting keys picked at random: each one is in a leaf nothing else in the batch
    // touches.
    let before = store.io_counters();
    let started = std::time::Instant::now();
    const BATCHES: usize = 80;
    for _ in 0..BATCHES {
        let mut ops = Vec::with_capacity(BATCH);
        for _ in 0..BATCH {
            let i = next();
            let alloc = store.alloc(100).unwrap();
            ops.push(WriteOp::Commit {
                key: key(i),
                alloc_id: alloc.alloc_id,
                size: 100,
                etag: etag(i),
                cas: CasCondition::None,
            });
        }
        for outcome in store.apply_write_batch(ops) {
            assert!(
                matches!(outcome, WriteOutcome::Committed(Ok(_))),
                "{outcome:?}"
            );
        }
    }
    let elapsed = started.elapsed();
    let after = store.io_counters();
    println!(
        "random overwrites: {} batches of {BATCH} in {elapsed:?}, {:.2} ms per batch, {:.0} objects per second; \
         {:.1} device reads per batch; {}",
        BATCHES,
        elapsed.as_secs_f64() * 1000.0 / BATCHES as f64,
        (BATCHES * BATCH) as f64 / elapsed.as_secs_f64(),
        (after.reads - before.reads) as f64 / BATCHES as f64,
        resident()
    );
}
