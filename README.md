# s3cache

运行在 AWS EBS io2 Multi-Attach（裸块设备，无需 mkfs）上的多节点共享类 S3 对象缓存，Rust 单进程实现，无需独立元数据服务，支持 1～16 台任意节点数自动选主与故障切换。

## 架构特点

- **1 块 meta 盘 + N 块 data 盘**：meta 盘用 NVMe Write Exclusive 锁（本地测试用 `flock`）选出唯一 Leader；data 盘不加锁，所有节点本机 `O_DIRECT` 直读直写。
- **元数据引擎**：`redb` v5 直接运行在 meta 裸盘（block 0 超级块、block 1 租约块、block 2 逻辑长度头、block 3..end 为 B-Tree），支持亿级对象与秒级切主。
- **高并发路径**：MVCC 无锁读（`GET`/`LIST` 不阻塞写事务）、`atime` 10 秒批量刷盘、`alloc` 纯内存占位、Group Commit 成组提交（单批最多 256 条共享 1 次 `fdatasync`）。
- **空间管理**：Slab 分配器（默认 4 MiB 页，小对象按 2 次幂分档，大对象占整页连续 Slab，空页自动跨档位复用；内存里按尺寸档和空闲区间建索引，分配耗时不随数据盘大小增长）+ LRU 水位线淘汰 + `gc_grace_ms` 宽限期保护 + 支持在线扩大已有 EBS 数据盘。

---

## 编译与测试（Linux）

目标平台为 Linux（`O_DIRECT`、NVMe 锁和块设备 rescan 均依赖 Linux 接口）。

```bash
# Release 编译
cargo build --release --locked
# 产物位于 target/release/s3cache

# 代码检查与全部测试
cargo clippy --locked --all-targets -- -D warnings
cargo test --locked --no-fail-fast
```

> 本地用稀疏文件测试时，确保 `TMPDIR` 所在文件系统支持 `O_DIRECT`（如 ext4 / xfs / btrfs），若不支持可在启动时加 `--direct false`。

---

## 使用方式

### 1. 初始化集群（在任意一台 EC2 执行一次）

在 meta 盘和所有 data 盘上写入 4 KiB 超级块（不做 mkfs）：

```bash
./s3cache init \
  --meta-device /dev/nvme1n1 \
  --data-devices /dev/nvme2n1,/dev/nvme3n1 \
  --alloc-unit 64K
```

常用参数：
- `--meta-device`：元数据块设备路径
- `--data-devices`：逗号分隔的数据块设备路径列表
- `--alloc-unit`：最小分配单元，4 KiB 的整数倍，默认 `64K`（支持 `K`/`M`/`G` 后缀），初始化后全集群固定
- `--force`：强制重新初始化已有超级块的设备

### 2. 启动节点（每台 EC2 一个进程）

```bash
# 节点 1（例如 10.0.1.11）
./s3cache serve \
  --node-id node-1 \
  --listen 0.0.0.0:9000 \
  --advertise-addr http://10.0.1.11:9000 \
  --meta-device /dev/nvme1n1 \
  --data-devices /dev/nvme2n1,/dev/nvme3n1 \
  --nvme-lock --nvme-key 1 \
  --slab-size 4M \
  --meta-cache-mib 256
```

其他节点只需修改 `--node-id`、`--advertise-addr` 和 `--nvme-key`（每台机器不同整数）。各台 EC2 上的 `--data-devices` 设备名顺序可以不同，节点会按超级块里的 `disk_id` 自动对齐。

常用参数说明：
- `--listen`：本机监听地址（给本机 OS `bind` 用，默认 `0.0.0.0:9000`）
- `--advertise-addr`：其他节点访问本节点的 URL（Leader 写进租约块供 Follower 转发元数据请求用）
- `--nvme-lock` / `--nvme-key`：生产环境启用 NVMe Write Exclusive 独占锁（本地单机测试可省略，默认使用 `flock`）
- `--direct`：是否启用 `O_DIRECT`（默认 `true`，不支持的文件系统可传 `--direct false`）
- `--slab-size`：Slab 页大小，必须为 `--alloc-unit` 的 2 次幂倍数且 `>= 2 * alloc_unit`（默认 `4M`）。集群第一次启动时定下并记录在 meta 盘上，之后所有节点都必须用相同的值启动，否则拒绝成为 Leader
- `--meta-cache-mib`：`redb` 内存页缓存上限，单位 MiB（默认 `256`，亿级对象建议调大至 `2048`～`8192`）
- `--watermark-high` / `--watermark-low`：LRU 淘汰触发与目标水位线（默认 `0.90` / `0.80`）
- `--gc-grace-ms`：删除/覆盖/淘汰后旧空间冻结宽限期，默认 `60000` ms
- `--pending-ttl-ms`：未提交 `alloc` 的过期回收时间，默认 `60000` ms
- `--max-object-mib`：单个对象最大体积，默认 `64` MiB

### 3. 本地单机快速体验

```bash
truncate -s 64M meta.img
truncate -s 256M data1.img data2.img

./s3cache init --meta-device meta.img --data-devices data1.img,data2.img

./s3cache serve \
  --node-id local-1 \
  --listen 127.0.0.1:9001 \
  --advertise-addr http://127.0.0.1:9001 \
  --meta-device meta.img \
  --data-devices data1.img,data2.img
```

---

## HTTP API

客户端连集群中**任意一台节点**即可：

### 对象读写与 CAS

```bash
# 写入对象
curl -X PUT http://10.0.1.11:9000/objects/models/a.bin --data-binary @a.bin

# 仅当 key 不存在时写入（已存在返回 412）
curl -X PUT -H "If-None-Match: *" http://10.0.1.11:9000/objects/k1 -d "v1"

# 仅当当前 ETag 匹配时覆盖（不匹配返回 412）
curl -X PUT -H "If-Match: <etag>" http://10.0.1.11:9000/objects/k1 -d "v2"

# 读取对象
curl http://10.0.1.12:9000/objects/models/a.bin -o a.bin

# 查询元信息（返回 ETag 和 Content-Length，不读数据体）
curl -I http://10.0.1.12:9000/objects/models/a.bin

# 删除对象（成功返回 204，不存在返回 404）
curl -X DELETE http://10.0.1.11:9000/objects/models/a.bin

# 按前缀列举对象
curl "http://10.0.1.11:9000/objects?prefix=models/"
```

### 运维接口

```bash
# 健康检查（返回节点 ID、角色 leader/follower、当前 leader 地址、epoch）
curl http://10.0.1.11:9000/healthz

# 集群统计（对象数、容量、空闲/活跃/GC/pending 字节、淘汰总数、各盘大小）
curl http://10.0.1.11:9000/stats
```

> 在 AWS 扩大已有 EBS 数据盘后，Leader 会在下一次续约租约时（约 1 秒内）自动采用新容量，无需重启或手动触发。但每台 EC2 上的进程若不是 root，需要先手动执行 `echo 1 > /sys/class/block/<dev>/device/rescan` 让该机的内核识别新容量；在那之前，该节点上读写新空间的请求会返回 `503` 并带 `Retry-After`，重试即可。
