//! Durability and recovery tests for the `redb`-backed metadata store on raw devices.

use s3cache::disk::{init_cluster, read_block_json, write_block_json};
use s3cache::io::{BLOCK_SIZE, DIRECT_SUPPORTED};
use s3cache::meta::{
    CasCondition, DEFAULT_SLAB_SIZE, MetaError, MetaOptions, MetaStore, Stats, WriteOp,
    WriteOutcome,
};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use tempfile::TempDir;

const MIB: u64 = 1024 * 1024;
type Store = Arc<Mutex<MetaStore>>;

struct Cluster {
    _dir: TempDir,
    meta: PathBuf,
    data: PathBuf,
}

fn cluster() -> Cluster {
    let dir = TempDir::new().unwrap();
    let meta = image(&dir, "meta.img", 4 * MIB);
    let data = image(&dir, "data.img", 4 * MIB);
    init_cluster(&meta, std::slice::from_ref(&data), false, 4096).unwrap();
    Cluster {
        _dir: dir,
        meta,
        data,
    }
}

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

fn open(meta: &Path) -> Store {
    Arc::new(Mutex::new(
        MetaStore::open_and_replay(meta, options()).unwrap(),
    ))
}

fn open_with(meta: &Path, opts: MetaOptions) -> Store {
    Arc::new(Mutex::new(MetaStore::open_and_replay(meta, opts).unwrap()))
}

fn put_with(store: &Store, key: &str, size: u64) {
    let mut s = store.lock().unwrap();
    let alloc = s.alloc(size).unwrap();
    s.commit(
        key.to_string(),
        alloc.alloc_id,
        size,
        format!("etag-{key}"),
        CasCondition::None,
    )
    .unwrap();
}

fn put(store: &Store, key: &str) {
    let mut s = store.lock().unwrap();
    let alloc = s.alloc(100).unwrap();
    s.commit(
        key.to_string(),
        alloc.alloc_id,
        100,
        format!("etag-{key}"),
        CasCondition::None,
    )
    .unwrap();
}

fn keys(store: &Store) -> Vec<String> {
    store
        .lock()
        .unwrap()
        .list("")
        .into_iter()
        .map(|o| o.key)
        .collect()
}

fn stats(store: &Store) -> Stats {
    store.lock().unwrap().stats()
}

#[test]
fn a_fresh_device_starts_empty_and_refuses_to_be_reinitialized() {
    let c = cluster();
    let store = open(&c.meta);
    assert_eq!(stats(&store).object_count, 0);
    assert_eq!(stats(&store).free_bytes, 4 * MIB - BLOCK_SIZE);

    let err = init_cluster(&c.meta, std::slice::from_ref(&c.data), false, 4096).unwrap_err();
    assert!(format!("{err:#}").contains("already initialized"));
}

#[test]
fn objects_pending_gc_and_slabs_survive_reopen() {
    let c = cluster();
    let store = open(&c.meta);

    for i in 0..50 {
        put(&store, &format!("k-{i:03}"));
    }
    store.lock().unwrap().delete("k-000").unwrap();
    store.lock().unwrap().delete("k-001").unwrap();
    let pending = store.lock().unwrap().alloc(100).unwrap();
    let before = stats(&store);
    assert_eq!(before.object_count, 48);
    assert_eq!(before.pending_bytes, BLOCK_SIZE);
    assert_eq!(before.gc_bytes, 2 * BLOCK_SIZE);
    drop(store);

    let reopened = open(&c.meta);
    let after = stats(&reopened);
    assert_eq!(after.object_count, before.object_count);
    assert_eq!(after.live_bytes, before.live_bytes);
    assert_eq!(after.gc_bytes, before.gc_bytes);
    // Uncommitted in-memory `alloc` is automatically reclaimed on restart (zero leak).
    assert_eq!(after.pending_bytes, 0);
    assert_eq!(after.free_bytes, before.free_bytes + BLOCK_SIZE);
    assert_eq!(keys(&reopened).len(), 48);

    let err = reopened
        .lock()
        .unwrap()
        .commit(
            "late".to_string(),
            pending.alloc_id,
            100,
            "etag-late".to_string(),
            CasCondition::None,
        )
        .unwrap_err();
    assert!(matches!(err, MetaError::InvalidAlloc(_)), "{err}");
}

#[test]
fn objects_round_up_to_the_allocation_unit() {
    const UNIT: u64 = 128 * 1024;
    let dir = TempDir::new().unwrap();
    let meta = image(&dir, "meta.img", 4 * MIB);
    let data = image(&dir, "data.img", MIB);
    init_cluster(&meta, &[data], false, UNIT).unwrap();

    let store = open(&meta);
    for i in 0..3 {
        put(&store, &format!("k-{i}"));
    }
    let st = stats(&store);
    assert_eq!(st.alloc_unit, UNIT);
    assert_eq!(st.capacity_bytes, 7 * UNIT);
    assert_eq!(st.live_bytes, 3 * UNIT);
    assert_eq!(st.free_bytes, 4 * UNIT);

    let err = store.lock().unwrap().alloc(5 * UNIT).unwrap_err();
    assert!(matches!(err, MetaError::NoSpace(_)), "{err}");
    let alloc = store.lock().unwrap().alloc(UNIT).unwrap();
    assert_eq!(alloc.alloc_len, UNIT);
}

#[test]
fn init_rejects_an_allocation_unit_that_is_not_whole_blocks() {
    let dir = TempDir::new().unwrap();
    let meta = image(&dir, "meta.img", 4 * MIB);
    let data = image(&dir, "data.img", MIB);
    let err = init_cluster(&meta, std::slice::from_ref(&data), false, 1000).unwrap_err();
    assert!(
        format!("{err:#}").contains("multiple of 4096 bytes"),
        "{err:#}"
    );

    let err = init_cluster(&meta, &[data], false, MIB).unwrap_err();
    assert!(format!("{err:#}").contains("too small"), "{err:#}");
}

#[test]
fn growth_is_persisted_and_restored_on_reopen() {
    let c = cluster();
    let store = open(&c.meta);
    assert_eq!(stats(&store).capacity_bytes, 4 * MIB - BLOCK_SIZE);

    // Smaller or unknown disks are ignored.
    let observed = store
        .lock()
        .unwrap()
        .observe_disk_sizes(&[(1, MIB), (7, 64 * MIB)])
        .unwrap();
    assert_eq!(observed, vec![]);

    // Grow the data device to 8 MiB.
    std::fs::OpenOptions::new()
        .write(true)
        .open(&c.data)
        .unwrap()
        .set_len(8 * MIB)
        .unwrap();
    let observed = store
        .lock()
        .unwrap()
        .observe_disk_sizes(&[(1, 8 * MIB)])
        .unwrap();
    assert_eq!(observed, vec![(1, 8 * MIB)]);
    let grown = stats(&store);
    assert_eq!(grown.capacity_bytes, 8 * MIB - BLOCK_SIZE);
    assert_eq!(grown.disk_sizes, [8 * MIB]);

    // The space beyond the old end is usable at once.
    let old_part = store.lock().unwrap().alloc(4 * MIB - BLOCK_SIZE).unwrap();
    assert_eq!(old_part.offset, BLOCK_SIZE);
    let beyond = store.lock().unwrap().alloc(MIB).unwrap();
    assert!(
        beyond.offset >= 4 * MIB,
        "handed out of space that did not exist before: {}",
        beyond.offset
    );
    store
        .lock()
        .unwrap()
        .commit(
            "old".to_string(),
            old_part.alloc_id,
            4 * MIB - BLOCK_SIZE,
            "etag-old".to_string(),
            CasCondition::None,
        )
        .unwrap();
    store
        .lock()
        .unwrap()
        .commit(
            "beyond".to_string(),
            beyond.alloc_id,
            MIB,
            "etag-beyond".to_string(),
            CasCondition::None,
        )
        .unwrap();

    let before_reopen = stats(&store);
    drop(store);

    let reopened = open(&c.meta);
    assert_eq!(stats(&reopened), before_reopen);
}

#[test]
fn the_slab_size_belongs_to_the_cluster_and_cannot_change_on_restart() {
    let c = cluster();
    let other = MetaOptions {
        slab_size: MIB,
        ..options()
    };
    drop(open_with(&c.meta, other.clone()));

    // Every node has to describe the slabs the way the cluster was created with.
    let err = MetaStore::open_and_replay(&c.meta, options())
        .err()
        .unwrap();
    let msg = format!("{err:#}");
    assert!(msg.contains("slab size of 1048576 bytes"), "{msg}");
    assert!(msg.contains("--slab-size 1048576"), "{msg}");
    // Opening it with the same size as before works.
    drop(open_with(&c.meta, other));
}

#[test]
fn a_meta_device_from_an_older_layout_is_refused_with_instructions() {
    let c = cluster();
    // Rewrite the superblock with the magic an earlier build left behind it.
    let raw = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(&c.meta)
        .unwrap();
    let mut superblock: s3cache::disk::MetaSuperblock = read_block_json(&raw, 0).unwrap().unwrap();
    superblock.magic = "S3CACHE_META_V4".to_string();
    write_block_json(&raw, 0, &superblock).unwrap();
    drop(raw);

    let err = MetaStore::open_and_replay(&c.meta, options())
        .err()
        .unwrap();
    let msg = format!("{err:#}");
    assert!(msg.contains("S3CACHE_META_V4"), "{msg}");
    assert!(msg.contains("init --force"), "{msg}");
}

/// Put `n` small objects in batches, to fill a device without one transaction per object.
fn put_many(store: &Store, from: usize, n: usize) {
    for first in (from..from + n).step_by(128) {
        let mut s = store.lock().unwrap();
        let ops = (first..(first + 128).min(from + n))
            .map(|i| {
                let alloc = s.alloc(100).unwrap();
                WriteOp::Commit {
                    key: format!("k-{i:04}"),
                    alloc_id: alloc.alloc_id,
                    size: 100,
                    etag: String::new(),
                    cas: CasCondition::None,
                }
            })
            .collect();
        for outcome in s.apply_write_batch(ops) {
            assert!(
                matches!(outcome, WriteOutcome::Committed(Ok(_))),
                "{outcome:?}"
            );
        }
    }
}

#[test]
fn an_object_that_cannot_fit_is_refused_without_evicting_anything() {
    let c = cluster();
    let store = open(&c.meta);
    // 850 units of 2047 put the live set past the low watermark and under the high one.
    put_many(&store, 0, 850);
    let before = stats(&store);
    assert!(before.live_bytes > before.low_watermark_bytes);
    assert!(before.live_bytes < before.high_watermark_bytes);
    let keys_before = keys(&store);

    let err = store.lock().unwrap().alloc(64 * MIB).unwrap_err();
    assert!(matches!(err, MetaError::NoSpace(_)), "{err}");
    // Nothing was dropped to make room for an object that no amount of room would hold.
    assert_eq!(stats(&store), before);
    assert_eq!(keys(&store), keys_before);
}

#[test]
fn growing_a_cut_short_slab_leaks_no_uncommitted_slot_after_restart() {
    let c = cluster();
    let store = open(&c.meta);
    // The 4 MiB device holds one slab that is one unit short of 4 MiB.
    assert_eq!(stats(&store).capacity_bytes, 4 * MIB - BLOCK_SIZE);
    put_with(&store, "kept", 100);
    let uncommitted = store.lock().unwrap().alloc(100).unwrap();
    assert_eq!(uncommitted.offset, 2 * BLOCK_SIZE);

    std::fs::OpenOptions::new()
        .write(true)
        .open(&c.data)
        .unwrap()
        .set_len(12 * MIB)
        .unwrap();
    let grown = store
        .lock()
        .unwrap()
        .observe_disk_sizes(&[(1, 12 * MIB)])
        .unwrap();
    assert_eq!(grown, vec![(1, 12 * MIB)]);
    // Block 0 is the superblock, so every slab after the first starts one block late and
    // the device ends one block before its last slab would.
    let capacity = 12 * MIB - BLOCK_SIZE;
    let live = stats(&store);
    assert_eq!(live.capacity_bytes, capacity);
    assert_eq!(live.free_bytes, capacity - 2 * BLOCK_SIZE);
    drop(store);

    let reopened = open(&c.meta);
    let after = stats(&reopened);
    assert_eq!(
        after.free_bytes,
        capacity - BLOCK_SIZE,
        "the abandoned slot is back"
    );
    assert_eq!(keys(&reopened), ["kept"]);
    // The slot the slab gained is usable, and so is the slab that appeared with it.
    let unit = reopened.lock().unwrap().alloc(100).unwrap();
    assert_eq!(unit.offset, 2 * BLOCK_SIZE);
    reopened
        .lock()
        .unwrap()
        .commit(
            "unit".to_string(),
            unit.alloc_id,
            100,
            "etag-unit".to_string(),
            CasCondition::None,
        )
        .unwrap();
    assert_eq!(
        reopened.lock().unwrap().get("unit").unwrap().offset,
        2 * BLOCK_SIZE
    );
    let whole = reopened.lock().unwrap().alloc(4 * MIB).unwrap();
    assert_eq!(
        (whole.offset, whole.alloc_len),
        (BLOCK_SIZE + 4 * MIB, 4 * MIB)
    );
    assert_eq!(
        stats(&reopened).free_bytes,
        capacity - 2 * BLOCK_SIZE - 4 * MIB
    );
}

#[test]
fn a_cut_short_slab_that_was_full_takes_objects_again_once_the_disk_grows() {
    let c = cluster();
    // Eviction off: the device is filled to the brim and everything must stay.
    let opts = MetaOptions {
        high_watermark: 1.0,
        low_watermark: 1.0,
        ..options()
    };
    let store = open_with(&c.meta, opts.clone());
    // The one slab of the 4 MiB device is a unit short: 1023 slots, all filled.
    put_many(&store, 0, 1023);
    let full = stats(&store);
    assert_eq!(full.free_bytes, 0);
    assert!(matches!(
        store.lock().unwrap().alloc(100).unwrap_err(),
        MetaError::NoSpace(_)
    ));

    std::fs::OpenOptions::new()
        .write(true)
        .open(&c.data)
        .unwrap()
        .set_len(5 * MIB)
        .unwrap();
    store
        .lock()
        .unwrap()
        .observe_disk_sizes(&[(1, 5 * MIB)])
        .unwrap();
    // The slab gained its last slot, and a second one appeared with 255.
    put_many(&store, 1023, 256);
    let last = store.lock().unwrap().get("k-1023").unwrap();
    assert_eq!(last.offset, 4 * MIB);
    assert_eq!(stats(&store).free_bytes, 0);
    assert!(matches!(
        store.lock().unwrap().alloc(100).unwrap_err(),
        MetaError::NoSpace(_)
    ));
    drop(store);

    // A new leader reads the slab as it is now, not as it was when it became full.
    let reopened = open_with(&c.meta, opts);
    assert_eq!(stats(&reopened).free_bytes, 0);
    assert_eq!(keys(&reopened).len(), 1279);
    assert_eq!(
        reopened.lock().unwrap().get("k-1023").unwrap().offset,
        4 * MIB
    );
    assert!(matches!(
        reopened.lock().unwrap().alloc(100).unwrap_err(),
        MetaError::NoSpace(_)
    ));
}

/// Slabs are persisted in shards of about 8 KiB. With 16 KiB slabs of 4 KiB units a shard
/// holds 2048 slabs, so two thousand-odd objects are enough to span more than one shard.
#[test]
fn slab_shards_carry_small_and_large_objects_across_shard_boundaries() {
    const SLAB: u64 = 16 * 1024;
    const SHARD_SLABS: u64 = 2048;
    // Singles up to eight slabs before the boundary, 70 for a long object, 14 shared by
    // pairs, and 2 left free.
    const SLABS: u64 = SHARD_SLABS - 8 + 70 + 14 + 2;
    const LONG: u64 = 70 * SLAB;
    let dir = TempDir::new().unwrap();
    let meta = image(&dir, "meta.img", 16 * MIB);
    let data = image(&dir, "data.img", BLOCK_SIZE + SLABS * SLAB);
    init_cluster(&meta, std::slice::from_ref(&data), false, BLOCK_SIZE).unwrap();
    let opts = MetaOptions {
        slab_size: SLAB,
        // Space that is deleted below has to come back within the test.
        gc_grace_ms: 1,
        // The device is filled to the brim: nothing may be evicted.
        high_watermark: 1.0,
        low_watermark: 1.0,
        ..options()
    };
    let capacity = SLABS * SLAB;
    let mut expected: Vec<(String, u64, u64)> = Vec::new();
    // Offsets are absolute: the superblock takes the first block of the device.
    let mut next = BLOCK_SIZE;
    for i in 0..SHARD_SLABS - 8 {
        expected.push((format!("single-{i:05}"), next, SLAB));
        next += SLAB;
    }
    // An object of 70 slabs, too long for the one-byte form, starting in the first shard
    // and ending in the second.
    expected.push(("long".to_string(), next, LONG));
    next += LONG;
    // Two 8 KiB objects share each of the slabs after it.
    for i in 0..14 {
        for half in 0..2 {
            expected.push((
                format!("pair-{i:02}-{half}"),
                next + half * SLAB / 2,
                SLAB / 2,
            ));
        }
        next += SLAB;
    }
    assert_eq!(next + 2 * SLAB, BLOCK_SIZE + capacity);

    /// Allocate and commit each object, checking that it lands exactly where expected.
    fn commit_exact(store: &Store, objects: &[(String, u64, u64)]) {
        for chunk in objects.chunks(128) {
            let mut s = store.lock().unwrap();
            let ops = chunk
                .iter()
                .map(|(key, offset, len)| {
                    let alloc = s.alloc(len - 1).unwrap();
                    assert_eq!((alloc.offset, alloc.alloc_len), (*offset, *len), "{key}");
                    WriteOp::Commit {
                        key: key.clone(),
                        alloc_id: alloc.alloc_id,
                        size: len - 1,
                        etag: String::new(),
                        cas: CasCondition::None,
                    }
                })
                .collect();
            for outcome in s.apply_write_batch(ops) {
                assert!(
                    matches!(outcome, WriteOutcome::Committed(Ok(_))),
                    "{outcome:?}"
                );
            }
        }
    }
    fn check(store: &Store, objects: &[(String, u64, u64)], free: u64) {
        let s = store.lock().unwrap();
        assert_eq!(s.stats().free_bytes, free);
        for (key, offset, len) in objects {
            let meta = s.get(key).unwrap();
            assert_eq!((meta.offset, meta.alloc_len), (*offset, *len), "{key}");
        }
    }

    let store = open_with(&meta, opts.clone());
    commit_exact(&store, &expected);
    check(&store, &expected, 2 * SLAB);
    {
        let mut s = store.lock().unwrap();
        for i in 0..2 {
            let alloc = s.alloc(SLAB).unwrap();
            assert_eq!((alloc.offset, alloc.alloc_len), (next + i * SLAB, SLAB));
        }
        assert!(
            s.alloc(SLAB).is_err(),
            "nothing but the two free slabs is free"
        );
        // Give space back on both sides of the boundary, including half a shared slab.
        s.delete("single-00000").unwrap();
        s.delete("long").unwrap();
        s.delete("pair-13-1").unwrap();
    }
    drop(store);

    // A new leader restores every shard, at the boundaries too. What was deleted has a
    // grace period of a millisecond, so it is free again by the time of the next pass.
    let deleted = ["single-00000", "long", "pair-13-1"];
    let live: Vec<(String, u64, u64)> = expected
        .iter()
        .filter(|(key, _, _)| !deleted.contains(&key.as_str()))
        .cloned()
        .collect();
    assert_eq!(live.len() + deleted.len(), expected.len());
    let freed = 2 * SLAB + SLAB + LONG + SLAB / 2;
    let store = open_with(&meta, opts.clone());
    std::thread::sleep(std::time::Duration::from_millis(5));
    store.lock().unwrap().run_gc();
    check(&store, &live, freed);
    drop(store);

    // A third leader sees the same, and what was freed is handed out where it used to be.
    let store = open_with(&meta, opts.clone());
    check(&store, &live, freed);
    let again = [
        ("single-00000".to_string(), BLOCK_SIZE, SLAB),
        (
            "long".to_string(),
            BLOCK_SIZE + (SHARD_SLABS - 8) * SLAB,
            LONG,
        ),
        (
            "half".to_string(),
            BLOCK_SIZE + (SHARD_SLABS - 8 + 70 + 13) * SLAB + SLAB / 2,
            SLAB / 2,
        ),
    ];
    commit_exact(&store, &again);
    let mut restored = live.clone();
    restored.extend(again.iter().cloned());
    check(&store, &restored, freed - SLAB - LONG - SLAB / 2);
}

/// A meta device that runs out of space mid-transaction must fail the whole batch and
/// leave the leader's memory describing exactly what the device holds.
#[test]
fn a_full_meta_device_fails_whole_batches_and_keeps_memory_and_disk_in_agreement() {
    let dir = TempDir::new().unwrap();
    // The smallest meta device `init` accepts: 512 KiB, 500 KiB of it for the database.
    let meta = image(&dir, "meta.img", 128 * BLOCK_SIZE);
    let data = image(&dir, "data.img", 4 * MIB);
    init_cluster(&meta, std::slice::from_ref(&data), false, BLOCK_SIZE).unwrap();
    let mut store = MetaStore::open_and_replay(&meta, options()).unwrap();

    // Keys of 2 KiB make the object table and the LRU index grow by about 4 KiB each.
    let key = |i: usize| format!("k-{i:05}-{}", "x".repeat(2048));
    let mut stored = 0usize;
    let mut failure = None;
    for i in 0..4000 {
        let ops: Vec<WriteOp> = (0..8)
            .map(|j| {
                let alloc = store.alloc(100).unwrap();
                WriteOp::Commit {
                    key: key(i * 8 + j),
                    alloc_id: alloc.alloc_id,
                    size: 100,
                    etag: String::new(),
                    cas: CasCondition::None,
                }
            })
            .collect();
        let outcomes = store.apply_write_batch(ops);
        let errors: Vec<String> = outcomes
            .iter()
            .filter_map(|o| match o {
                WriteOutcome::Committed(Err(e)) => Some(format!("{e:#}")),
                WriteOutcome::Committed(Ok(_)) => None,
                WriteOutcome::Deleted(res) => res.as_ref().err().map(|e| format!("{e:#}")),
            })
            .collect();
        if errors.is_empty() {
            stored += 8;
            continue;
        }
        // A batch is all or nothing: either every operation went through or none did.
        assert_eq!(errors.len(), 8, "a batch was half applied: {errors:?}");
        failure = Some(errors[0].clone());
        break;
    }
    let failure = failure.expect("the meta device never filled up");
    println!("meta device full after {stored} objects: {failure}");

    let failed = store.stats();
    assert_eq!(failed.object_count, stored as u64);
    assert_eq!(failed.live_bytes, stored as u64 * BLOCK_SIZE);
    assert_eq!(failed.gc_bytes, 0);
    // The allocations of the failed batch are still pending, and nothing else is reserved.
    assert_eq!(failed.pending_bytes, 8 * BLOCK_SIZE);
    assert_eq!(
        failed.free_bytes,
        failed.capacity_bytes - (stored as u64 + 8) * BLOCK_SIZE
    );
    // The leader stays usable: what was committed is still there.
    for i in 0..stored {
        assert!(store.get(&key(i)).is_ok());
    }
    drop(store);

    let reopened = MetaStore::open_and_replay(&meta, options()).unwrap();
    let after = reopened.stats();
    assert_eq!(after.object_count, stored as u64);
    assert_eq!(after.live_bytes, stored as u64 * BLOCK_SIZE);
    assert_eq!(
        after.free_bytes,
        after.capacity_bytes - stored as u64 * BLOCK_SIZE
    );
    for i in 0..stored {
        assert!(reopened.get(&key(i)).is_ok());
    }
}
