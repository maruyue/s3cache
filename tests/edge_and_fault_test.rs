//! Functional correctness, boundary, and fault-injection tests for s3cache.

mod common;

use common::*;
use reqwest::StatusCode;
use s3cache::data::etag_of;
use s3cache::disk::{DEFAULT_ALLOC_UNIT, init_cluster};
use s3cache::io::{AlignedBuf, BLOCK_SIZE, DIRECT_SUPPORTED, read_exact_at, write_all_at};
use s3cache::meta::{
    CasCondition, DEFAULT_SLAB_SIZE, MetaError, MetaOptions, MetaStore, ObjectMeta,
};
use s3cache::node::{AllocRequest, HealthStatus, Node, NodeConfig};
use std::fs::OpenOptions;
use std::path::{Path, PathBuf};
use std::time::Duration;
use tempfile::TempDir;

#[tokio::test]
async fn group_commit_concurrent_puts_deletes_and_mvcc_reads() {
    let dir = TempDir::new().unwrap();
    let meta = create_disk(&dir, "meta.img", 8 * MIB);
    let data = create_disk(&dir, "data.img", 16 * MIB);
    init_cluster(
        &meta,
        std::slice::from_ref(&data),
        false,
        DEFAULT_ALLOC_UNIT,
    )
    .unwrap();

    let client = reqwest::Client::new();
    let n1 = TestNode::start("n1", meta.clone(), vec![data.clone()], Tuning::default()).await;
    wait_for_role(&client, &n1, "leader").await;
    let n2 = TestNode::start("n2", meta.clone(), vec![data.clone()], Tuning::default()).await;
    wait_for_role(&client, &n2, "follower").await;

    // 96 concurrent PUTs split across leader and follower -> exercised through Group Commit.
    let mut handles = Vec::new();
    for i in 0..96usize {
        let client = client.clone();
        let addr = if i % 2 == 0 {
            n1.addr.clone()
        } else {
            n2.addr.clone()
        };
        handles.push(tokio::spawn(async move {
            let body = vec![(i % 251) as u8; 1024 + (i * 37) % 8192];
            let resp = client
                .put(format!("{addr}/objects/gc-{i:03}"))
                .body(body.clone())
                .send()
                .await
                .unwrap();
            assert_eq!(resp.status(), StatusCode::OK, "put gc-{i:03}");
            (i, body)
        }));
    }
    let mut expected = Vec::new();
    for h in handles {
        expected.push(h.await.unwrap());
    }

    // Concurrent MVCC reads + concurrent deletes on the first 32 keys.
    let mut rw_handles = Vec::new();
    for (i, body) in &expected {
        let i = *i;
        let body = body.clone();
        let client = client.clone();
        let addr = if i % 2 == 0 {
            n2.addr.clone()
        } else {
            n1.addr.clone()
        };
        if i < 32 {
            rw_handles.push(tokio::spawn(async move {
                let status = client
                    .delete(format!("{addr}/objects/gc-{i:03}"))
                    .send()
                    .await
                    .unwrap()
                    .status();
                assert_eq!(status, StatusCode::NO_CONTENT, "delete gc-{i:03}");
            }));
        } else {
            rw_handles.push(tokio::spawn(async move {
                let resp = client
                    .get(format!("{addr}/objects/gc-{i:03}"))
                    .send()
                    .await
                    .unwrap();
                assert_eq!(resp.status(), StatusCode::OK, "get gc-{i:03}");
                assert_eq!(resp.bytes().await.unwrap().as_ref(), body.as_slice());
            }));
        }
    }
    for h in rw_handles {
        h.await.unwrap();
    }

    let st = stats(&client, &n1).await;
    assert_eq!(st.object_count, 64);
    assert_eq!(
        st.free_bytes + st.live_bytes + st.gc_bytes + st.pending_bytes,
        st.capacity_bytes
    );

    // Survives full cluster restart.
    n2.stop().await;
    n1.stop().await;
    let n3 = TestNode::start("n3", meta, vec![data], Tuning::default()).await;
    wait_for_role(&client, &n3, "leader").await;
    assert_eq!(stats(&client, &n3).await.object_count, 64);
    for (i, body) in expected {
        let resp = client
            .get(format!("{}/objects/gc-{i:03}", n3.addr))
            .send()
            .await
            .unwrap();
        if i < 32 {
            assert_eq!(resp.status(), StatusCode::NOT_FOUND);
        } else {
            assert_eq!(resp.status(), StatusCode::OK);
            assert_eq!(resp.bytes().await.unwrap().as_ref(), body.as_slice());
        }
    }
    n3.stop().await;
}

#[tokio::test]
async fn cas_edge_cases_quoted_etag_missing_key_and_concurrent_overwrite_race() {
    let dir = TempDir::new().unwrap();
    let meta = create_disk(&dir, "meta.img", 4 * MIB);
    let data = create_disk(&dir, "data.img", 4 * MIB);
    init_cluster(
        &meta,
        std::slice::from_ref(&data),
        false,
        DEFAULT_ALLOC_UNIT,
    )
    .unwrap();

    let client = reqwest::Client::new();
    let n1 = TestNode::start("n1", meta, vec![data], Tuning::default()).await;
    wait_for_role(&client, &n1, "leader").await;

    // If-Match on a non-existent key -> 412, and its temporary extent is reclaimed after grace.
    let res = client
        .put(format!("{}/objects/absent", n1.addr))
        .header("If-Match", etag_of(b"anything"))
        .body("nope")
        .send()
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::PRECONDITION_FAILED);

    // DELETE on non-existent key -> 404.
    let res = client
        .delete(format!("{}/objects/absent", n1.addr))
        .send()
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::NOT_FOUND);

    // Create v1, then overwrite using a quoted ETag `"<etag>"`.
    let v1 = b"version-1".to_vec();
    let r = client
        .put(format!("{}/objects/k", n1.addr))
        .header("If-None-Match", "*")
        .body(v1.clone())
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), StatusCode::OK);

    let v2 = b"version-2".to_vec();
    let r = client
        .put(format!("{}/objects/k", n1.addr))
        .header("If-Match", format!("\"{}\"", etag_of(&v1)))
        .body(v2.clone())
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), StatusCode::OK);

    // 16 concurrent writers race with If-Match: etag(v2). Exactly 1 must win, 15 must get 412.
    let expected_etag = etag_of(&v2);
    let mut handles = Vec::new();
    for i in 0..16 {
        let client = client.clone();
        let addr = n1.addr.clone();
        let etag = expected_etag.clone();
        handles.push(tokio::spawn(async move {
            client
                .put(format!("{addr}/objects/k"))
                .header("If-Match", etag)
                .body(format!("racer-{i}"))
                .send()
                .await
                .unwrap()
                .status()
        }));
    }
    let mut ok = 0;
    let mut conflict = 0;
    for h in handles {
        match h.await.unwrap() {
            StatusCode::OK => ok += 1,
            StatusCode::PRECONDITION_FAILED => conflict += 1,
            other => panic!("unexpected status {other}"),
        }
    }
    assert_eq!((ok, conflict), (1, 15));

    // Delete twice: first 204, second 404.
    assert_eq!(
        client
            .delete(format!("{}/objects/k", n1.addr))
            .send()
            .await
            .unwrap()
            .status(),
        StatusCode::NO_CONTENT
    );
    assert_eq!(
        client
            .delete(format!("{}/objects/k", n1.addr))
            .send()
            .await
            .unwrap()
            .status(),
        StatusCode::NOT_FOUND
    );

    // Wait for GC grace: all space must return cleanly.
    eventually("all freed space to return", || {
        Box::pin(async {
            let st = stats(&client, &n1).await;
            st.gc_bytes == 0 && st.pending_bytes == 0 && st.free_bytes == st.capacity_bytes
        })
    })
    .await;

    n1.stop().await;
}

#[tokio::test]
async fn slab_mixed_sizes_and_reclamation_across_classes() {
    let dir = TempDir::new().unwrap();
    let meta = create_disk(&dir, "meta.img", 4 * MIB);
    // 20 MiB data disk with 4 MiB slabs: 4 full slabs + 1 partial tail slab (enough for 4 classes).
    let data = create_disk(&dir, "data.img", 20 * MIB);
    init_cluster(
        &meta,
        std::slice::from_ref(&data),
        false,
        DEFAULT_ALLOC_UNIT,
    )
    .unwrap();

    let tuning = Tuning {
        gc_grace_ms: 100,
        high_watermark: 1.0,
        low_watermark: 1.0,
        ..Tuning::default()
    };
    let client = reqwest::Client::new();
    let n1 = TestNode::start("n1", meta, vec![data], tuning).await;
    wait_for_role(&client, &n1, "leader").await;

    // Mix of sizes spanning every power-of-two small class and a 2-slab large object.
    let sizes: &[usize] = &[
        0,
        1,
        4095,
        4096,
        4097,
        64 * 1024,
        64 * 1024 + 1,
        200 * 1024,
        1024 * 1024,
        4 * 1024 * 1024 + 100, // 2 slabs (8 MiB)? Wait: 12 MiB disk has 2 full slabs -> 8 MiB fits once small slabs are freed!
    ];

    // Write all small sizes first (fits in slabs), verify exact bytes back.
    for (idx, &sz) in sizes[..sizes.len() - 1].iter().enumerate() {
        let body: Vec<u8> = (0..sz).map(|b| ((b + idx) % 251) as u8).collect();
        let r = client
            .put(format!("{}/objects/sz-{idx}", n1.addr))
            .body(body.clone())
            .send()
            .await
            .unwrap();
        assert_eq!(r.status(), StatusCode::OK, "put sz-{idx} ({sz} bytes)");
        let got = client
            .get(format!("{}/objects/sz-{idx}", n1.addr))
            .send()
            .await
            .unwrap();
        assert_eq!(got.status(), StatusCode::OK);
        assert_eq!(got.bytes().await.unwrap().as_ref(), body.as_slice());
    }

    // Delete all small objects and wait for GC -> slabs return to Free pool.
    for idx in 0..sizes.len() - 1 {
        assert_eq!(
            client
                .delete(format!("{}/objects/sz-{idx}", n1.addr))
                .send()
                .await
                .unwrap()
                .status(),
            StatusCode::NO_CONTENT
        );
    }
    eventually("small slabs reclaimed to free pool", || {
        Box::pin(async {
            let st = stats(&client, &n1).await;
            st.gc_bytes == 0 && st.free_bytes == st.capacity_bytes
        })
    })
    .await;

    // Now a 5 MiB large object (needs 2 consecutive 4 MiB slabs = 8 MiB) must succeed!
    let big: Vec<u8> = (0..(5 * 1024 * 1024)).map(|b| (b % 199) as u8).collect();
    let r = client
        .put(format!("{}/objects/big", n1.addr))
        .body(big.clone())
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), StatusCode::OK);
    let got = client
        .get(format!("{}/objects/big", n1.addr))
        .send()
        .await
        .unwrap();
    assert_eq!(got.status(), StatusCode::OK);
    assert_eq!(got.bytes().await.unwrap().as_ref(), big.as_slice());

    n1.stop().await;
}

// =========================================================================
// 2. Boundary conditions
// =========================================================================

#[tokio::test]
async fn body_size_boundaries_empty_exact_limit_and_over_limit() {
    let dir = TempDir::new().unwrap();
    let meta = create_disk(&dir, "meta.img", 4 * MIB);
    let data = create_disk(&dir, "data.img", 4 * MIB);
    init_cluster(
        &meta,
        std::slice::from_ref(&data),
        false,
        DEFAULT_ALLOC_UNIT,
    )
    .unwrap();

    let limit = 16 * 1024;
    let tuning = Tuning {
        max_body_bytes: limit,
        ..Tuning::default()
    };
    let client = reqwest::Client::new();
    let n1 = TestNode::start("n1", meta, vec![data], tuning).await;
    wait_for_role(&client, &n1, "leader").await;

    // 0-byte empty object.
    let r = client
        .put(format!("{}/objects/empty", n1.addr))
        .body(Vec::<u8>::new())
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), StatusCode::OK);
    let head = client
        .head(format!("{}/objects/empty", n1.addr))
        .send()
        .await
        .unwrap();
    assert_eq!(head.status(), StatusCode::OK);
    assert_eq!(head.headers().get("content-length").unwrap(), "0");
    assert_eq!(
        head.headers().get("etag").unwrap().to_str().unwrap(),
        format!("\"{}\"", etag_of(&[]))
    );
    let got = client
        .get(format!("{}/objects/empty", n1.addr))
        .send()
        .await
        .unwrap();
    assert!(got.bytes().await.unwrap().is_empty());

    // Exact max_body_bytes -> 200 OK.
    let exact = vec![0x42u8; limit];
    let r = client
        .put(format!("{}/objects/exact", n1.addr))
        .body(exact.clone())
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), StatusCode::OK);

    // max_body_bytes + 1 -> 413 Payload Too Large, no space consumed.
    let before = stats(&client, &n1).await;
    let over = vec![0x43u8; limit + 1];
    let r = client
        .put(format!("{}/objects/over", n1.addr))
        .body(over)
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), StatusCode::PAYLOAD_TOO_LARGE);
    assert_eq!(stats(&client, &n1).await.object_count, before.object_count);

    n1.stop().await;
}

#[tokio::test]
async fn key_and_list_prefix_boundaries() {
    let dir = TempDir::new().unwrap();
    let meta = create_disk(&dir, "meta.img", 4 * MIB);
    let data = create_disk(&dir, "data.img", 4 * MIB);
    init_cluster(
        &meta,
        std::slice::from_ref(&data),
        false,
        DEFAULT_ALLOC_UNIT,
    )
    .unwrap();

    let client = reqwest::Client::new();
    let n1 = TestNode::start("n1", meta, vec![data], Tuning::default()).await;
    wait_for_role(&client, &n1, "leader").await;

    let long_key = format!("deep/{}", "x".repeat(400));
    let keys = ["a/1", "a/2", "b/1", long_key.as_str()];
    for k in keys {
        let r = client
            .put(format!("{}/objects/{k}", n1.addr))
            .body(k.as_bytes().to_vec())
            .send()
            .await
            .unwrap();
        assert_eq!(r.status(), StatusCode::OK, "put {k}");
    }

    let list = |prefix: &str| {
        let client = client.clone();
        let addr = n1.addr.clone();
        let prefix = prefix.to_string();
        async move {
            client
                .get(format!("{addr}/objects"))
                .query(&[("prefix", prefix)])
                .send()
                .await
                .unwrap()
                .json::<Vec<ObjectMeta>>()
                .await
                .unwrap()
        }
    };
    assert_eq!(list("").await.len(), 4);
    assert_eq!(list("a/").await.len(), 2);
    assert_eq!(list("deep/").await.len(), 1);
    assert_eq!(list("nonexistent/").await.len(), 0);

    n1.stop().await;
}

#[test]
fn invalid_options_and_slab_sizes_are_rejected() {
    let dir = TempDir::new().unwrap();
    let meta = create_disk(&dir, "meta.img", 4 * MIB);
    let data = create_disk(&dir, "data.img", 4 * MIB);
    init_cluster(&meta, &[data], false, DEFAULT_ALLOC_UNIT).unwrap();

    let base = MetaOptions {
        direct: DIRECT_SUPPORTED,
        gc_grace_ms: 1000,
        pending_ttl_ms: 1000,
        high_watermark: 0.9,
        low_watermark: 0.8,
        slab_size: DEFAULT_SLAB_SIZE,
        meta_cache_bytes: 4 * MIB as usize,
    };

    // Invalid watermarks.
    for (low, high) in [(0.0, 0.9), (0.95, 0.9), (0.5, 1.1), (-0.1, 0.5)] {
        let mut opts = base.clone();
        opts.low_watermark = low;
        opts.high_watermark = high;
        assert!(
            MetaStore::open_and_replay(&meta, opts).is_err(),
            "watermarks ({low}, {high}) must be rejected"
        );
    }

    // Invalid slab sizes (must be power-of-two multiple of 64 KiB and >= 128 KiB).
    for bad_slab in [0, 32 * KIB, 64 * KIB, 96 * KIB, 3 * 64 * KIB, 5 * 64 * KIB] {
        let mut opts = base.clone();
        opts.slab_size = bad_slab;
        assert!(
            MetaStore::open_and_replay(&meta, opts).is_err(),
            "slab_size {bad_slab} must be rejected"
        );
    }
}

// =========================================================================
// 3. Faults and error handling
// =========================================================================

#[tokio::test]
async fn corrupted_data_block_is_rejected_with_503_checksum_mismatch() {
    let dir = TempDir::new().unwrap();
    let meta = create_disk(&dir, "meta.img", 4 * MIB);
    let data = create_disk(&dir, "data.img", 4 * MIB);
    init_cluster(
        &meta,
        std::slice::from_ref(&data),
        false,
        DEFAULT_ALLOC_UNIT,
    )
    .unwrap();

    let client = reqwest::Client::new();
    let n1 = TestNode::start("n1", meta, vec![data.clone()], Tuning::default()).await;
    wait_for_role(&client, &n1, "leader").await;

    let body = vec![0x77u8; 8192];
    let placed: ObjectMeta = client
        .put(format!("{}/objects/victim", n1.addr))
        .body(body)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();

    // Flip 1 byte in the data device at the object's extent (simulating bit-rot / stale write).
    {
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&data)
            .unwrap();
        let mut block = AlignedBuf::new(BLOCK_SIZE as usize);
        read_exact_at(&file, block.as_mut_slice(), placed.offset).unwrap();
        block.as_mut_slice()[42] ^= 0x01;
        write_all_at(&file, block.as_slice(), placed.offset).unwrap();
        file.sync_data().unwrap();
    }

    let resp = client
        .get(format!("{}/objects/victim", n1.addr))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(resp.headers().get("retry-after").unwrap(), "1");

    n1.stop().await;
}

#[test]
fn invalid_cluster_and_device_configurations_are_rejected() {
    let dir = TempDir::new().unwrap();
    let uninit_meta = create_disk(&dir, "uninit.img", 4 * MIB);
    let data1 = create_disk(&dir, "data1.img", 4 * MIB);
    let data2 = create_disk(&dir, "data2.img", 4 * MIB);

    let make_cfg = |meta: &Path, data: Vec<PathBuf>| NodeConfig {
        node_id: "n".to_string(),
        advertise_addr: "http://127.0.0.1:1".to_string(),
        meta_path: meta.to_path_buf(),
        data_paths: data,
        direct: DIRECT_SUPPORTED,
        use_nvme_lock: false,
        nvme_key: 1,
        lease_ttl_ms: 300,
        gc_grace_ms: 1000,
        pending_ttl_ms: 1000,
        high_watermark: 0.9,
        low_watermark: 0.8,
        slab_size: DEFAULT_SLAB_SIZE,
        meta_cache_bytes: 4 * MIB as usize,
        max_body_bytes: 4 * MIB as usize,
    };

    // Uninitialized meta device.
    assert!(Node::new(make_cfg(&uninit_meta, vec![data1.clone()])).is_err());

    // Initialize cluster A with 2 data disks.
    let meta_a = create_disk(&dir, "meta_a.img", 4 * MIB);
    init_cluster(
        &meta_a,
        &[data1.clone(), data2.clone()],
        false,
        DEFAULT_ALLOC_UNIT,
    )
    .unwrap();

    // Missing one data disk.
    assert!(Node::new(make_cfg(&meta_a, vec![data1.clone()])).is_err());
    // Duplicate data disk.
    assert!(Node::new(make_cfg(&meta_a, vec![data1.clone(), data1.clone()])).is_err());

    // Data disk from a different cluster.
    let meta_b = create_disk(&dir, "meta_b.img", 4 * MIB);
    let data_b = create_disk(&dir, "data_b.img", 4 * MIB);
    init_cluster(
        &meta_b,
        std::slice::from_ref(&data_b),
        false,
        DEFAULT_ALLOC_UNIT,
    )
    .unwrap();
    assert!(Node::new(make_cfg(&meta_a, vec![data1.clone(), data_b])).is_err());

    // Corrupt meta superblock CRC.
    {
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&meta_a)
            .unwrap();
        let mut blk = AlignedBuf::new(BLOCK_SIZE as usize);
        read_exact_at(&file, blk.as_mut_slice(), 0).unwrap();
        blk.as_mut_slice()[12] ^= 0xff;
        write_all_at(&file, blk.as_slice(), 0).unwrap();
        file.sync_data().unwrap();
    }
    assert!(Node::new(make_cfg(&meta_a, vec![data1, data2])).is_err());
}

#[tokio::test]
async fn abandoned_alloc_is_reclaimed_after_pending_ttl_and_grace() {
    let dir = TempDir::new().unwrap();
    let meta = create_disk(&dir, "meta.img", 4 * MIB);
    // 256 KiB data disk -> 3 units of 64 KiB usable.
    let data = create_disk(&dir, "data.img", 256 * KIB);
    init_cluster(
        &meta,
        std::slice::from_ref(&data),
        false,
        DEFAULT_ALLOC_UNIT,
    )
    .unwrap();

    let tuning = Tuning {
        pending_ttl_ms: 150,
        gc_grace_ms: 150,
        high_watermark: 1.0,
        low_watermark: 1.0,
        ..Tuning::default()
    };
    let client = reqwest::Client::new();
    let n1 = TestNode::start("n1", meta, vec![data], tuning).await;
    wait_for_role(&client, &n1, "leader").await;

    // Reserve all 3 units via /_internal/alloc without ever committing.
    for _ in 0..3 {
        let r = client
            .post(format!("{}/_internal/alloc", n1.addr))
            .json(&AllocRequest { size: 60_000 })
            .send()
            .await
            .unwrap();
        assert_eq!(r.status(), StatusCode::OK);
    }
    // Disk is now full of abandoned allocations -> 507.
    assert_eq!(
        client
            .put(format!("{}/objects/k1", n1.addr))
            .body(vec![1u8; 1024])
            .send()
            .await
            .unwrap()
            .status(),
        StatusCode::INSUFFICIENT_STORAGE
    );

    // After pending_ttl_ms + gc_grace_ms, all 3 units are automatically reclaimed.
    eventually("abandoned allocs reclaimed", || {
        Box::pin(async {
            let st = stats(&client, &n1).await;
            st.pending_bytes == 0 && st.gc_bytes == 0 && st.free_bytes == st.capacity_bytes
        })
    })
    .await;

    assert_eq!(
        client
            .put(format!("{}/objects/k1", n1.addr))
            .body(vec![1u8; 1024])
            .send()
            .await
            .unwrap()
            .status(),
        StatusCode::OK
    );

    n1.stop().await;
}

#[tokio::test]
async fn three_node_chained_failover_preserves_all_data() {
    let dir = TempDir::new().unwrap();
    let meta = create_disk(&dir, "meta.img", 4 * MIB);
    let data = create_disk(&dir, "data.img", 8 * MIB);
    init_cluster(
        &meta,
        std::slice::from_ref(&data),
        false,
        DEFAULT_ALLOC_UNIT,
    )
    .unwrap();

    let client = reqwest::Client::new();
    let n1 = TestNode::start("n1", meta.clone(), vec![data.clone()], Tuning::default()).await;
    wait_for_role(&client, &n1, "leader").await;
    let n2 = TestNode::start("n2", meta.clone(), vec![data.clone()], Tuning::default()).await;
    let n3 = TestNode::start("n3", meta, vec![data], Tuning::default()).await;
    wait_for_role(&client, &n2, "follower").await;
    wait_for_role(&client, &n3, "follower").await;

    // Write under n1.
    assert_eq!(
        client
            .put(format!("{}/objects/phase-1", n2.addr))
            .body("from-phase-1")
            .send()
            .await
            .unwrap()
            .status(),
        StatusCode::OK
    );

    // Failover 1: stop n1 -> either n2 or n3 becomes leader.
    n1.stop().await;
    eventually("n2 or n3 becomes leader", || {
        Box::pin(async {
            let h2 = client
                .get(format!("{}/healthz", n2.addr))
                .send()
                .await
                .unwrap()
                .json::<HealthStatus>()
                .await
                .unwrap();
            let h3 = client
                .get(format!("{}/healthz", n3.addr))
                .send()
                .await
                .unwrap()
                .json::<HealthStatus>()
                .await
                .unwrap();
            (h2.role == "leader") ^ (h3.role == "leader")
        })
    })
    .await;

    let h2 = client
        .get(format!("{}/healthz", n2.addr))
        .send()
        .await
        .unwrap()
        .json::<HealthStatus>()
        .await
        .unwrap();
    let (second_leader, survivor) = if h2.role == "leader" {
        (n2, n3)
    } else {
        (n3, n2)
    };

    // Wait for survivor to learn the new leader's address (or retry once if it still had n1 cached).
    eventually("survivor accepts PUT through the new leader", || {
        Box::pin(async {
            client
                .put(format!("{}/objects/phase-2", survivor.addr))
                .body("from-phase-2")
                .send()
                .await
                .unwrap()
                .status()
                == StatusCode::OK
        })
    })
    .await;

    // Failover 2: stop second_leader -> survivor becomes leader.
    second_leader.stop().await;
    wait_for_role(&client, &survivor, "leader").await;

    for (k, v) in [("phase-1", "from-phase-1"), ("phase-2", "from-phase-2")] {
        let resp = client
            .get(format!("{}/objects/{k}", survivor.addr))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK, "{k}");
        assert_eq!(resp.bytes().await.unwrap().as_ref(), v.as_bytes());
    }

    survivor.stop().await;
}

#[test]
fn batched_atime_flush_persists_hot_access_and_survives_reopen() {
    let dir = TempDir::new().unwrap();
    let meta = create_disk(&dir, "meta.img", 4 * MIB);
    let data = create_disk(&dir, "data.img", 4 * MIB);
    init_cluster(&meta, &[data], false, 4096).unwrap();

    let opts = MetaOptions {
        direct: DIRECT_SUPPORTED,
        gc_grace_ms: 60_000,
        pending_ttl_ms: 60_000,
        high_watermark: 0.9,
        low_watermark: 0.8,
        slab_size: DEFAULT_SLAB_SIZE,
        meta_cache_bytes: 4 * MIB as usize,
    };

    let mut store = MetaStore::open_and_replay(&meta, opts.clone()).unwrap();
    let a = store.alloc(100).unwrap();
    let created = store
        .commit(
            "hot".to_string(),
            a.alloc_id,
            100,
            "etag-hot".to_string(),
            CasCondition::None,
        )
        .unwrap();
    std::thread::sleep(Duration::from_millis(5));
    let touched = store.get("hot").unwrap();
    assert!(touched.atime_ms > created.atime_ms);

    // Flush buffered atime to redb, reopen, and verify the updated atime persisted.
    store.flush_atime();
    drop(store);

    let reopened = MetaStore::open_and_replay(&meta, opts).unwrap();
    let after = reopened.get("hot").unwrap();
    assert!(after.atime_ms >= touched.atime_ms);

    // Non-existent key returns NotFound.
    assert!(matches!(
        reopened.get("missing"),
        Err(MetaError::NotFound(_))
    ));
}
