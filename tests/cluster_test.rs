//! Multi-node behaviour, driven through the HTTP API against real processes-in-threads
//! sharing the same disk image files.

mod common;

use common::*;
use reqwest::StatusCode;
use s3cache::data::etag_of;
use s3cache::meta::Extent;
use s3cache::node::HealthStatus;
use std::time::Duration;
use tempfile::TempDir;

#[tokio::test]
async fn single_node_crud_and_cas() {
    let dir = TempDir::new().unwrap();
    let meta = create_disk(&dir, "meta.img", 2 * MIB);
    let data1 = create_disk(&dir, "data1.img", 4 * MIB);
    let data2 = create_disk(&dir, "data2.img", 4 * MIB);
    init(&meta, &[data1.clone(), data2.clone()]);

    let n1 = TestNode::start("n1", meta, vec![data1, data2], Tuning::default()).await;
    let client = reqwest::Client::new();
    wait_for_role(&client, &n1, "leader").await;

    // Create only if absent.
    let created = client
        .put(format!("{}/objects/bucket/a.txt", n1.addr))
        .header("If-None-Match", "*")
        .body("hello v1")
        .send()
        .await
        .unwrap();
    assert_eq!(created.status(), StatusCode::OK);
    let (status, v1) = get(&client, &n1, "bucket/a.txt").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(v1, b"hello v1");
    let etag = etag_of(&v1);
    let served = client
        .get(format!("{}/objects/bucket/a.txt", n1.addr))
        .send()
        .await
        .unwrap();
    assert_eq!(
        served.headers().get("etag").unwrap().to_str().unwrap(),
        format!("\"{etag}\"")
    );

    let conflict = client
        .put(format!("{}/objects/bucket/a.txt", n1.addr))
        .header("If-None-Match", "*")
        .body("hello v2")
        .send()
        .await
        .unwrap();
    assert_eq!(conflict.status(), StatusCode::PRECONDITION_FAILED);

    // Replace only if the ETag still matches.
    let stale = client
        .put(format!("{}/objects/bucket/a.txt", n1.addr))
        .header("If-Match", etag_of(b"something else"))
        .body("hello v2")
        .send()
        .await
        .unwrap();
    assert_eq!(stale.status(), StatusCode::PRECONDITION_FAILED);
    let replaced = client
        .put(format!("{}/objects/bucket/a.txt", n1.addr))
        .header("If-Match", &etag)
        .body("hello v2 updated")
        .send()
        .await
        .unwrap();
    assert_eq!(replaced.status(), StatusCode::OK);

    let (status, body) = get(&client, &n1, "bucket/a.txt").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body, b"hello v2 updated");

    // HEAD advertises the ETag and the length without a body.
    let head = client
        .head(format!("{}/objects/bucket/a.txt", n1.addr))
        .send()
        .await
        .unwrap();
    assert_eq!(head.status(), StatusCode::OK);
    assert_eq!(
        head.headers().get("etag").unwrap().to_str().unwrap(),
        format!("\"{}\"", etag_of(b"hello v2 updated"))
    );
    assert!(head.bytes().await.unwrap().is_empty());

    let deleted = client
        .delete(format!("{}/objects/bucket/a.txt", n1.addr))
        .send()
        .await
        .unwrap();
    assert_eq!(deleted.status(), StatusCode::NO_CONTENT);
    assert_eq!(
        get(&client, &n1, "bucket/a.txt").await.0,
        StatusCode::NOT_FOUND
    );

    n1.stop().await;
}

#[tokio::test]
async fn two_node_failover_and_disk_id_mapping() {
    let dir = TempDir::new().unwrap();
    let meta = create_disk(&dir, "meta.img", 2 * MIB);
    let data1 = create_disk(&dir, "data1.img", 4 * MIB);
    let data2 = create_disk(&dir, "data2.img", 4 * MIB);
    init(&meta, &[data1.clone(), data2.clone()]);

    let client = reqwest::Client::new();
    let n1 = TestNode::start(
        "n1",
        meta.clone(),
        vec![data1.clone(), data2.clone()],
        Tuning::default(),
    )
    .await;
    wait_for_role(&client, &n1, "leader").await;

    // The second node lists its devices in the opposite order: the superblock disk_id has
    // to be what maps a volume, not the position on the command line.
    let n2 = TestNode::start(
        "n2",
        meta,
        vec![data2.clone(), data1.clone()],
        Tuning::default(),
    )
    .await;
    wait_for_role(&client, &n2, "follower").await;
    let health = client
        .get(format!("{}/healthz", n2.addr))
        .send()
        .await
        .unwrap()
        .json::<HealthStatus>()
        .await
        .unwrap();
    assert_eq!(health.leader_addr.as_deref(), Some(n1.addr.as_str()));

    // Written through the follower's API, read back through the leader's.
    assert_eq!(
        put(&client, &n2, "k1", b"written-by-follower".to_vec()).await,
        StatusCode::OK
    );
    assert_eq!(get(&client, &n1, "k1").await.1, b"written-by-follower");
    // And the other way round, landing on the second disk.
    assert_eq!(
        put(&client, &n1, "k2", b"written-by-leader".to_vec()).await,
        StatusCode::OK
    );
    assert_eq!(get(&client, &n2, "k2").await.1, b"written-by-leader");

    n1.stop().await;
    wait_for_role(&client, &n2, "leader").await;
    assert_eq!(get(&client, &n2, "k1").await.1, b"written-by-follower");
    assert_eq!(get(&client, &n2, "k2").await.1, b"written-by-leader");
    assert_eq!(
        put(&client, &n2, "k3", b"after-failover".to_vec()).await,
        StatusCode::OK
    );

    n2.stop().await;
}

#[tokio::test]
async fn three_node_concurrent_cas_and_multi_disk_balance() {
    let dir = TempDir::new().unwrap();
    let meta = create_disk(&dir, "meta.img", 2 * MIB);
    let data1 = create_disk(&dir, "data1.img", 4 * MIB);
    let data2 = create_disk(&dir, "data2.img", 4 * MIB);
    init(&meta, &[data1.clone(), data2.clone()]);

    let client = reqwest::Client::new();
    let n1 = TestNode::start(
        "n1",
        meta.clone(),
        vec![data1.clone(), data2.clone()],
        Tuning::default(),
    )
    .await;
    wait_for_role(&client, &n1, "leader").await;
    let n2 = TestNode::start(
        "n2",
        meta.clone(),
        vec![data1.clone(), data2.clone()],
        Tuning::default(),
    )
    .await;
    let n3 = TestNode::start("n3", meta, vec![data1, data2], Tuning::default()).await;
    wait_for_role(&client, &n2, "follower").await;
    wait_for_role(&client, &n3, "follower").await;

    // All three race to create the same key; the leader has to pick exactly one.
    let race = |node: &TestNode, body: &'static str| {
        let client = client.clone();
        let addr = node.addr.clone();
        async move {
            client
                .put(format!("{addr}/objects/race-key"))
                .header("If-None-Match", "*")
                .body(body)
                .send()
                .await
                .unwrap()
                .status()
        }
    };
    let statuses = tokio::join!(
        race(&n1, "from-n1"),
        race(&n2, "from-n2"),
        race(&n3, "from-n3")
    );
    let statuses = [statuses.0, statuses.1, statuses.2];
    let winners: Vec<_> = statuses.iter().filter(|&&s| s == StatusCode::OK).collect();
    let losers: Vec<_> = statuses
        .iter()
        .filter(|&&s| s == StatusCode::PRECONDITION_FAILED)
        .collect();
    assert_eq!(
        (winners.len(), losers.len()),
        (1, 2),
        "one winner, two conflicts: {statuses:?}"
    );

    // Objects spread over both disks.
    let mut disk_ids = Vec::new();
    for i in 0..6 {
        let node = [&n1, &n2, &n3][i % 3];
        let response = client
            .put(format!("{}/objects/item-{i}", node.addr))
            .body(format!("payload-{i}"))
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        disk_ids.push(
            response
                .json::<s3cache::meta::ObjectMeta>()
                .await
                .unwrap()
                .disk_id,
        );
    }
    assert!(
        disk_ids.contains(&1) && disk_ids.contains(&2),
        "both data disks get used: {disk_ids:?}"
    );

    let listed = client
        .get(format!("{}/objects?prefix=item-", n2.addr))
        .send()
        .await
        .unwrap()
        .json::<Vec<s3cache::meta::ObjectMeta>>()
        .await
        .unwrap();
    assert_eq!(listed.len(), 6);

    n3.stop().await;
    n2.stop().await;
    n1.stop().await;
}

#[tokio::test]
async fn eviction_keeps_hot_objects_and_reclaims_space() {
    const OBJECT: u64 = 64 * KIB;

    let dir = TempDir::new().unwrap();
    let meta = create_disk(&dir, "meta.img", 2 * MIB);
    let data = create_disk(&dir, "data.img", 4 * MIB);
    init(&meta, std::slice::from_ref(&data));

    // Evict between 30% and 50% of the 4 MiB data disk. Freed extents stay reserved for
    // the whole test, so every number below is exact rather than timing dependent.
    let tuning = Tuning {
        high_watermark: 0.5,
        low_watermark: 0.3,
        gc_grace_ms: 60_000,
        ..Tuning::default()
    };
    let n1 = TestNode::start("n1", meta, vec![data], tuning).await;
    let client = reqwest::Client::new();
    wait_for_role(&client, &n1, "leader").await;

    // 64 KiB each: 63 would fill the disk, so the cache has to turn over twice over.
    let body = vec![0xab; OBJECT as usize];
    for i in 0..40 {
        assert_eq!(
            put(&client, &n1, &format!("obj-{i:02}"), body.clone()).await,
            StatusCode::OK,
            "write {i}"
        );
        // obj-02 is re-read after every later write, so it is never the least recently used.
        tokio::time::sleep(Duration::from_millis(4)).await;
        if i >= 2 {
            assert_eq!(get(&client, &n1, "obj-02").await.0, StatusCode::OK);
        }
    }

    assert_eq!(
        get(&client, &n1, "obj-02").await.1,
        body,
        "the hot object survives every sweep"
    );
    assert_eq!(
        get(&client, &n1, "obj-39").await.0,
        StatusCode::OK,
        "the newest object survives"
    );
    assert_eq!(
        get(&client, &n1, "obj-00").await.0,
        StatusCode::NOT_FOUND,
        "the coldest object is gone"
    );
    assert_eq!(get(&client, &n1, "obj-01").await.0, StatusCode::NOT_FOUND);

    // The first sweep runs when the 32nd object arrives. Each object is one 64 KiB unit and
    // the disk holds 63 of them, so the low watermark (30%) is 18 objects: 13 go at once,
    // and each of the 8 later writes costs one more eviction.
    let snapshot = stats(&client, &n1).await;
    let kept = snapshot.low_watermark_bytes / OBJECT;
    assert_eq!(
        snapshot.object_count,
        kept + 1,
        "the low watermark plus the object just written: {snapshot:?}"
    );
    assert_eq!(
        snapshot.evicted_total,
        40 - snapshot.object_count,
        "{snapshot:?}"
    );
    assert_eq!(snapshot.live_bytes, snapshot.object_count * OBJECT);
    assert_eq!(
        get(&client, &n1, "obj-21").await.0,
        StatusCode::NOT_FOUND,
        "the oldest cold object of the last sweep"
    );
    assert_eq!(
        get(&client, &n1, "obj-22").await.0,
        StatusCode::OK,
        "the next one is still cached"
    );

    // Evicted extents are still reserved for readers inside their grace period.
    assert_eq!(
        snapshot.gc_bytes,
        snapshot.evicted_total * OBJECT,
        "{snapshot:?}"
    );
    assert_eq!(
        snapshot.free_bytes + snapshot.live_bytes + snapshot.gc_bytes + snapshot.pending_bytes,
        snapshot.capacity_bytes,
        "every byte of the data disk is accounted for: {snapshot:?}"
    );

    n1.stop().await;
}

#[tokio::test]
async fn a_full_cache_reports_insufficient_storage_until_space_is_freed() {
    const OBJECT: u64 = 64 * KIB;

    let dir = TempDir::new().unwrap();
    let meta = create_disk(&dir, "meta.img", 2 * MIB);
    let data = create_disk(&dir, "data.img", 4 * MIB);
    init(&meta, std::slice::from_ref(&data));

    // Eviction switched off: nothing is ever below the watermark.
    let tuning = Tuning {
        high_watermark: 1.0,
        low_watermark: 1.0,
        gc_grace_ms: 200,
        ..Tuning::default()
    };
    let n1 = TestNode::start("n1", meta, vec![data], tuning).await;
    let client = reqwest::Client::new();
    wait_for_role(&client, &n1, "leader").await;

    let body = vec![0x5a; OBJECT as usize];
    let mut full_at = None;
    for i in 0..70 {
        let status = put(&client, &n1, &format!("obj-{i:02}"), body.clone()).await;
        if status == StatusCode::INSUFFICIENT_STORAGE {
            full_at = Some(i);
            break;
        }
        assert_eq!(status, StatusCode::OK, "write {i}");
    }
    let full_at = full_at.expect("the cache must fill up");
    assert_eq!(
        full_at, 63,
        "63 objects of 64 KiB fit next to the superblock"
    );

    let snapshot = stats(&client, &n1).await;
    assert_eq!(snapshot.object_count, 63);
    assert_eq!(
        snapshot.evicted_total, 0,
        "nothing is evicted when eviction is disabled"
    );

    // Freeing two objects makes room for exactly two more, once the grace period has passed.
    for key in ["obj-00", "obj-01"] {
        assert_eq!(
            client
                .delete(format!("{}/objects/{key}", n1.addr))
                .send()
                .await
                .unwrap()
                .status(),
            StatusCode::NO_CONTENT
        );
    }
    assert_eq!(
        put(&client, &n1, "too-early", body.clone()).await,
        StatusCode::INSUFFICIENT_STORAGE,
        "freed extents are still reserved for readers inside the grace period"
    );
    eventually("deleted extents to be reclaimed", || {
        Box::pin(async { stats(&client, &n1).await.gc_bytes == 0 })
    })
    .await;
    assert_eq!(
        put(&client, &n1, "obj-63", body.clone()).await,
        StatusCode::OK
    );
    assert_eq!(
        put(&client, &n1, "obj-64", body.clone()).await,
        StatusCode::OK
    );
    assert_eq!(
        put(&client, &n1, "obj-65", body).await,
        StatusCode::INSUFFICIENT_STORAGE
    );

    n1.stop().await;
}

#[tokio::test]
async fn objects_and_their_space_survive_a_restart() {
    const OBJECT: u64 = 64 * KIB;

    let dir = TempDir::new().unwrap();
    let meta = create_disk(&dir, "meta.img", 4 * MIB);
    let data = create_disk(&dir, "data.img", 8 * MIB);
    init(&meta, std::slice::from_ref(&data));

    // Long grace and TTL, so freed extents and the allocation in flight outlive the restart.
    let tuning = Tuning {
        gc_grace_ms: 60_000,
        pending_ttl_ms: 60_000,
        ..Tuning::default()
    };
    let first = TestNode::start("first", meta.clone(), vec![data.clone()], tuning.clone()).await;
    let client = reqwest::Client::new();
    wait_for_role(&client, &first, "leader").await;

    let body: Vec<u8> = (0..OBJECT as usize).map(|i| (i % 256) as u8).collect();
    for i in 0..100 {
        assert_eq!(
            put(&client, &first, &format!("obj-{i:03}"), body.clone()).await,
            StatusCode::OK
        );
    }

    // Leave behind in-flight allocation and grace-queue state across a restart.
    let alloc = client
        .post(format!("{}/_internal/alloc", first.addr))
        .json(&s3cache::node::AllocRequest { size: 60_000 })
        .send()
        .await
        .unwrap()
        .json::<s3cache::meta::AllocResponse>()
        .await
        .unwrap();
    for key in ["obj-000", "obj-001"] {
        client
            .delete(format!("{}/objects/{key}", first.addr))
            .send()
            .await
            .unwrap();
    }
    assert_eq!(get(&client, &first, "obj-005").await.0, StatusCode::OK);

    let before = stats(&client, &first).await;
    assert_eq!(before.object_count, 98);
    assert_eq!(
        before.pending_bytes,
        s3cache::io::align_up_to(60_000, s3cache::disk::DEFAULT_ALLOC_UNIT),
        "the allocation is still in flight"
    );
    assert_eq!(
        before.gc_bytes,
        2 * OBJECT,
        "the deleted objects are inside their grace period"
    );

    first.stop().await;

    let second = TestNode::start("second", meta, vec![data], tuning).await;
    wait_for_role(&client, &second, "leader").await;
    let after = stats(&client, &second).await;
    assert_eq!(after.object_count, before.object_count);
    assert_eq!(after.live_bytes, before.live_bytes);
    assert_eq!(after.gc_bytes, before.gc_bytes);
    // Uncommitted in-memory `alloc` is reclaimed on restart, not leaked.
    assert_eq!(after.pending_bytes, 0);
    assert_eq!(after.free_bytes, before.free_bytes + before.pending_bytes);

    for i in 0..100 {
        let key = format!("obj-{i:03}");
        let expected = if i < 2 {
            StatusCode::NOT_FOUND
        } else {
            StatusCode::OK
        };
        let (status, read_back) = get(&client, &second, &key).await;
        assert_eq!(status, expected, "{key}");
        if expected == StatusCode::OK {
            assert_eq!(read_back, body, "{key}");
        }
    }

    // Because `alloc` is in-memory only, an uncommitted allocation from before the restart
    // is rejected cleanly so the client retries.
    let extent = Extent {
        disk_id: alloc.disk_id,
        offset: alloc.offset,
        alloc_len: alloc.alloc_len,
    };
    let late: Vec<u8> = (0..60_000).map(|i| (i % 7) as u8).collect();
    let etag = second
        .node
        .data
        .write_object("late", &extent, &late)
        .unwrap();
    let committed = client
        .post(format!("{}/_internal/commit", second.addr))
        .json(&s3cache::node::CommitRequest {
            key: "late".to_string(),
            alloc_id: alloc.alloc_id,
            size: late.len() as u64,
            etag,
            cas: s3cache::meta::CasCondition::None,
        })
        .send()
        .await
        .unwrap();
    assert_eq!(committed.status(), StatusCode::BAD_REQUEST);
    assert_eq!(get(&client, &second, "late").await.0, StatusCode::NOT_FOUND);

    second.stop().await;
}

#[tokio::test]
async fn a_new_leader_finds_everything_the_old_one_stored() {
    let dir = TempDir::new().unwrap();
    let meta = create_disk(&dir, "meta.img", 4 * MIB);
    let data1 = create_disk(&dir, "data1.img", 4 * MIB);
    let data2 = create_disk(&dir, "data2.img", 4 * MIB);
    init(&meta, &[data1.clone(), data2.clone()]);

    let client = reqwest::Client::new();
    let n1 = TestNode::start(
        "n1",
        meta.clone(),
        vec![data1.clone(), data2.clone()],
        Tuning::default(),
    )
    .await;
    wait_for_role(&client, &n1, "leader").await;
    let n2 = TestNode::start("n2", meta, vec![data1, data2], Tuning::default()).await;
    wait_for_role(&client, &n2, "follower").await;

    let nodes = [&n1, &n2];
    for i in 0..100 {
        let node = nodes[i % 2];
        let body = format!("payload-{i}").into_bytes();
        assert_eq!(
            put(&client, node, &format!("obj-{i:03}"), body).await,
            StatusCode::OK
        );
    }
    for i in 100..106 {
        let node = nodes[i % 2];
        let body = format!("payload-{i}").into_bytes();
        assert_eq!(
            put(&client, node, &format!("obj-{i:03}"), body).await,
            StatusCode::OK
        );
    }
    let before = stats(&client, &n1).await;

    n1.stop().await;
    wait_for_role(&client, &n2, "leader").await;

    let after = stats(&client, &n2).await;
    assert_eq!(after.object_count, 106);
    assert_eq!(after.live_bytes, before.live_bytes);
    assert_eq!(after.evicted_total, 0);
    for i in 0..106 {
        let (status, read_back) = get(&client, &n2, &format!("obj-{i:03}")).await;
        assert_eq!(status, StatusCode::OK, "obj-{i:03}");
        assert_eq!(read_back, format!("payload-{i}").into_bytes());
    }

    n2.stop().await;
}

#[tokio::test]
async fn keys_with_reserved_characters_forward_to_leader() {
    let dir = TempDir::new().unwrap();
    let meta = create_disk(&dir, "meta.img", 2 * MIB);
    let data = create_disk(&dir, "data.img", 4 * MIB);
    init(&meta, std::slice::from_ref(&data));

    let client = reqwest::Client::new();
    let n1 = TestNode::start("n1", meta.clone(), vec![data.clone()], Tuning::default()).await;
    wait_for_role(&client, &n1, "leader").await;
    let n2 = TestNode::start("n2", meta, vec![data], Tuning::default()).await;
    wait_for_role(&client, &n2, "follower").await;

    // Decodes to: "a b/c?d=e#f%20g"
    let encoded = "a%20b/c%3Fd%3De%23f%2520g";
    let body = b"tricky".to_vec();
    let response = client
        .put(format!("{}/objects/{encoded}", n2.addr))
        .body(body.clone())
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(
        response
            .json::<s3cache::meta::ObjectMeta>()
            .await
            .unwrap()
            .key,
        "a b/c?d=e#f%20g"
    );

    assert_eq!(
        get(&client, &n1, encoded).await.1,
        body,
        "read through the leader"
    );
    assert_eq!(
        get(&client, &n2, encoded).await.1,
        body,
        "read through the follower"
    );

    n2.stop().await;
    n1.stop().await;
}

#[tokio::test]
async fn a_follower_serves_before_its_first_election_tick() {
    let dir = TempDir::new().unwrap();
    let meta = create_disk(&dir, "meta.img", 2 * MIB);
    let data = create_disk(&dir, "data.img", 4 * MIB);
    init(&meta, std::slice::from_ref(&data));

    let client = reqwest::Client::new();
    let leader = TestNode::start(
        "leader",
        meta.clone(),
        vec![data.clone()],
        Tuning::default(),
    )
    .await;
    wait_for_role(&client, &leader, "leader").await;

    // A node that has just started has not run an election tick, so it does not know the
    // leader yet. With the default 5s lease that lasts up to 1.7s, and requests must go
    // through all the same: the leader's address is in the lease block.
    let late = TestNode::start_without_election("late", meta, vec![data]).await;
    let health = client
        .get(format!("{}/healthz", late.addr))
        .send()
        .await
        .unwrap()
        .json::<HealthStatus>()
        .await
        .unwrap();
    assert_eq!(health.role, "follower");
    assert_eq!(
        health.leader_addr, None,
        "precondition: the node has not discovered the leader"
    );

    let body = b"through a follower before its first election tick".to_vec();
    assert_eq!(
        put(&client, &late, "k1", body.clone()).await,
        StatusCode::OK
    );
    assert_eq!(get(&client, &leader, "k1").await.1, body);
    assert_eq!(
        get(&client, &late, "k1").await.1,
        body,
        "reads need the leader's metadata too"
    );
    assert_eq!(stats(&client, &late).await.object_count, 1);
    assert_eq!(
        get(&client, &late, "missing").await.0,
        StatusCode::NOT_FOUND
    );

    late.stop().await;
    leader.stop().await;
}

#[tokio::test]
async fn growing_a_data_device_is_picked_up_without_a_restart() {
    const OBJECT: u64 = 64 * KIB;
    const BEFORE: u64 = 256 * KIB;
    const AFTER: u64 = 1024 * KIB;

    let dir = TempDir::new().unwrap();
    let meta = create_disk(&dir, "meta.img", 2 * MIB);
    let data = create_disk(&dir, "data.img", BEFORE);
    init(&meta, std::slice::from_ref(&data));

    // Eviction off: this is about space appearing, not about objects leaving.
    let tuning = Tuning {
        high_watermark: 1.0,
        low_watermark: 1.0,
        ..Tuning::default()
    };
    let client = reqwest::Client::new();
    let n1 = TestNode::start("n1", meta.clone(), vec![data.clone()], tuning.clone()).await;
    wait_for_role(&client, &n1, "leader").await;
    let n2 = TestNode::start("n2", meta.clone(), vec![data.clone()], tuning).await;
    wait_for_role(&client, &n2, "follower").await;

    // Unit 0 holds the superblock, so three 64 KiB objects fill the 256 KiB device.
    let body = vec![0x11; OBJECT as usize];
    let nodes = [&n1, &n2];
    for i in 0..3 {
        let node = nodes[i % 2];
        let status = put(&client, node, &format!("obj-{i}"), body.clone()).await;
        assert_eq!(status, StatusCode::OK, "obj-{i}");
    }
    assert_eq!(
        put(&client, &n1, "obj-3", body.clone()).await,
        StatusCode::INSUFFICIENT_STORAGE
    );
    assert_eq!(stats(&client, &n2).await.capacity_bytes, BEFORE - OBJECT);

    // The volume grows under the running nodes. The leader's kernel reports the new size at
    // once, and the leader adopts it the next time it renews its lease.
    grow(&data, AFTER);
    eventually("the leader to adopt the grown device", || {
        Box::pin(async {
            let snapshot = stats(&client, &n1).await;
            snapshot.capacity_bytes == AFTER - OBJECT && snapshot.disk_sizes == [AFTER]
        })
    })
    .await;

    // The new space is usable at once by either node, without a restart.
    let response = client
        .put(format!("{}/objects/obj-3", n2.addr))
        .body(body.clone())
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let placed = response.json::<s3cache::meta::ObjectMeta>().await.unwrap();
    assert!(
        placed.offset >= BEFORE,
        "the object went into space that did not exist before: {placed:?}"
    );
    assert_eq!(get(&client, &n1, "obj-3").await.1, body);
    let snapshot = stats(&client, &n1).await;
    assert_eq!(snapshot.object_count, 4);
    assert_eq!(
        snapshot.evicted_total, 0,
        "nothing had to be evicted to make room"
    );

    // It is durable: a node that starts later finds the recorded size in the metadata.
    n2.stop().await;
    n1.stop().await;
    let n3 = TestNode::start("n3", meta, vec![data], Tuning::default()).await;
    wait_for_role(&client, &n3, "leader").await;
    assert_eq!(stats(&client, &n3).await.capacity_bytes, AFTER - OBJECT);
    assert_eq!(get(&client, &n3, "obj-3").await.1, body);

    n3.stop().await;
}

#[tokio::test]
async fn a_node_that_has_not_rescanned_gets_a_retryable_answer_until_it_does() {
    const OBJECT: u64 = 64 * KIB;
    const BEFORE: u64 = 256 * KIB;
    const AFTER: u64 = 1024 * KIB;

    let dir = TempDir::new().unwrap();
    let meta = create_disk(&dir, "meta.img", 2 * MIB);
    let seen_by_leader = create_disk(&dir, "data-leader.img", BEFORE);
    init(&meta, std::slice::from_ref(&seen_by_leader));
    // Each node opens its own image of the same device, the way two instances each see a
    // shared volume through their own kernel.
    let seen_by_laggard = dir.path().join("data-laggard.img");
    std::fs::copy(&seen_by_leader, &seen_by_laggard).unwrap();

    let tuning = Tuning {
        high_watermark: 1.0,
        low_watermark: 1.0,
        ..Tuning::default()
    };
    let client = reqwest::Client::new();
    let leader = TestNode::start(
        "leader",
        meta.clone(),
        vec![seen_by_leader.clone()],
        tuning.clone(),
    )
    .await;
    wait_for_role(&client, &leader, "leader").await;
    let laggard = TestNode::start("laggard", meta, vec![seen_by_laggard.clone()], tuning).await;
    wait_for_role(&client, &laggard, "follower").await;

    let body = vec![0x22; OBJECT as usize];
    assert_eq!(
        put(&client, &laggard, "obj-0", body.clone()).await,
        StatusCode::OK,
        "obj-0"
    );
    for i in 1..3 {
        let status = put(&client, &leader, &format!("obj-{i}"), body.clone()).await;
        assert_eq!(status, StatusCode::OK, "obj-{i}");
    }

    // The leader's host has adopted the grown volume; the leader notices on its own.
    grow(&seen_by_leader, AFTER);
    let expected = AFTER - OBJECT;
    eventually("the leader to adopt the grown device", || {
        Box::pin(async { stats(&client, &leader).await.capacity_bytes == expected })
    })
    .await;
    assert_eq!(
        put(&client, &leader, "obj-3", body.clone()).await,
        StatusCode::OK,
        "the leader can use the new space"
    );

    // The other host has not rescanned. Its device still ends where the volume used to, so
    // it says so and asks the client to retry, rather than failing the transfer or making
    // something up. The node does not rescan by itself: that needs root.
    let response = client
        .get(format!("{}/objects/obj-3", laggard.addr))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(response.headers().get("retry-after").unwrap(), "1");
    let msg = response.text().await.unwrap();
    assert!(
        msg.contains("data disk 1") && msg.contains("has not rescanned"),
        "{msg}"
    );
    assert_eq!(
        put(&client, &laggard, "obj-4", body.clone()).await,
        StatusCode::SERVICE_UNAVAILABLE,
        "a write into the new space is refused the same way"
    );
    assert_eq!(
        get(&client, &leader, "obj-3").await.0,
        StatusCode::OK,
        "the leader is unaffected"
    );
    assert_eq!(
        get(&client, &laggard, "obj-0").await.1,
        body,
        "what lies within reach is still served"
    );

    // Once the operator rescans on that host (so it sees the grown volume and its bytes),
    // everything works there too, again without a restart.
    std::fs::copy(&seen_by_leader, &seen_by_laggard).unwrap();
    assert_eq!(get(&client, &laggard, "obj-3").await.1, body);
    assert_eq!(
        put(&client, &laggard, "obj-4", body.clone()).await,
        StatusCode::OK
    );
    assert_eq!(get(&client, &laggard, "obj-4").await.1, body);

    laggard.stop().await;
    leader.stop().await;
}

#[tokio::test]
async fn a_follower_rediscovers_the_leader_without_waiting_for_an_election_tick() {
    let dir = TempDir::new().unwrap();
    let meta = create_disk(&dir, "meta.img", 4 * MIB);
    let data = create_disk(&dir, "data.img", 4 * MIB);
    init(&meta, std::slice::from_ref(&data));

    let client = reqwest::Client::new();
    let n1 = TestNode::start("n1", meta.clone(), vec![data.clone()], Tuning::default()).await;
    wait_for_role(&client, &n1, "leader").await;
    let n2 = TestNode::start("n2", meta.clone(), vec![data.clone()], Tuning::default()).await;
    wait_for_role(&client, &n2, "follower").await;
    assert_eq!(put(&client, &n1, "k", b"v1".to_vec()).await, StatusCode::OK);

    // This node never runs an election tick, so whatever leader address it learns, it keeps.
    // A real follower refreshes that address at most once per tick: with the default 5 s lease
    // it would forward every request to the previous leader for up to 1.7 s after a failover.
    let late = TestNode::start_without_election("late", meta.clone(), vec![data.clone()]).await;
    assert_eq!(get(&client, &late, "k").await.1, b"v1");
    assert_eq!(
        leader_of(&client, &late).await.as_deref(),
        Some(n1.addr.as_str())
    );

    // The leader dies outright: its address refuses connections.
    n1.crash().await;
    wait_for_role(&client, &n2, "leader").await;
    assert_eq!(
        get(&client, &late, "k").await.1,
        b"v1",
        "the first request after the failover must not be sent to the dead leader for good"
    );
    assert_eq!(
        leader_of(&client, &late).await.as_deref(),
        Some(n2.addr.as_str())
    );
    assert_eq!(
        put(&client, &late, "k2", b"v2".to_vec()).await,
        StatusCode::OK
    );

    // The leader changes while the previous one is still reachable: it answers that it is not
    // the leader any more, which must also send the follower back to the lease block.
    let n3 = TestNode::start("n3", meta.clone(), vec![data.clone()], Tuning::default()).await;
    wait_for_role(&client, &n3, "follower").await;
    n2.step_down(&client).await;
    wait_for_role(&client, &n3, "leader").await;
    // The node that stepped down no longer runs election ticks, so it too learns the new
    // leader on demand, from the first request it is asked to forward.
    assert_eq!(get(&client, &n2, "k2").await.1, b"v2");
    assert_eq!(
        leader_of(&client, &n2).await.as_deref(),
        Some(n3.addr.as_str())
    );
    // `late` still holds n2's address, and n2 answers that it is no longer the leader: that
    // must send `late` back to the lease block just like a refused connection does.
    assert_eq!(get(&client, &late, "k2").await.1, b"v2");
    assert_eq!(
        leader_of(&client, &late).await.as_deref(),
        Some(n3.addr.as_str())
    );

    late.stop().await;
    n2.stop().await;
    n3.stop().await;
}
