use anyhow::Result;
use clap::{ArgAction, Parser, Subcommand};
use s3cache::disk::init_cluster;
use s3cache::http::build_router;
use s3cache::io::DIRECT_SUPPORTED;
use s3cache::node::{Node, NodeConfig};
use std::path::PathBuf;
use tokio::net::TcpListener;
use tokio::sync::watch;
use tracing::info;
use uuid::Uuid;

#[derive(Parser)]
#[command(
    name = "s3cache",
    about = "Multi-node shared S3-like object cache over AWS EBS io2 Multi-Attach"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Initialize 1 meta device and N data devices with 4KiB superblocks
    Init {
        #[arg(long)]
        meta_device: PathBuf,
        #[arg(long, value_delimiter = ',', required = true)]
        data_devices: Vec<PathBuf>,
        #[arg(long, default_value_t = false)]
        force: bool,
        /// Amount of data disk space the smallest object takes up: space is handed out in
        /// whole units of this size. Larger units fragment less and waste more on small
        /// objects. Accepts K/M/G suffixes.
        #[arg(long, default_value = "64K", value_name = "SIZE", value_parser = size_in_bytes)]
        alloc_unit: u64,
    },
    /// Run a single-process s3cache node (works with 1, 2, 3..16 nodes)
    Serve {
        #[arg(long)]
        node_id: Option<String>,
        #[arg(long, default_value = "0.0.0.0:9000")]
        listen: String,
        /// Base URL through which other nodes reach this one (e.g. http://10.0.1.12:9000)
        #[arg(long)]
        advertise_addr: String,
        #[arg(long)]
        meta_device: PathBuf,
        #[arg(long, value_delimiter = ',', required = true)]
        data_devices: Vec<PathBuf>,
        /// Bypass the page cache with O_DIRECT; pass `false` on filesystems without O_DIRECT
        #[arg(long, default_value_t = DIRECT_SUPPORTED, action = ArgAction::Set)]
        direct: bool,
        /// Use AWS EBS io2 NVMe Write Exclusive reservation instead of local flock
        #[arg(long, default_value_t = false)]
        nvme_lock: bool,
        #[arg(long, default_value_t = 1)]
        nvme_key: u64,
        #[arg(long, default_value_t = 5000)]
        lease_ttl_ms: u64,
        /// How long a freed extent stays reserved for readers holding its old location
        #[arg(long, default_value_t = 60_000)]
        gc_grace_ms: u64,
        /// How long an allocation whose object never gets committed is kept
        #[arg(long, default_value_t = 60_000)]
        pending_ttl_ms: u64,
        /// Fraction of data capacity at which eviction of least recently used objects starts
        #[arg(long, default_value_t = 0.90)]
        watermark_high: f64,
        /// Fraction of data capacity that eviction shrinks the live set down to
        #[arg(long, default_value_t = 0.80)]
        watermark_low: f64,
        /// Slab page size (power-of-two multiple of --alloc-unit, e.g. 4M)
        #[arg(long, default_value = "4M", value_parser = size_in_bytes)]
        slab_size: u64,
        /// In-memory page cache size for the redb metadata database, in MiB
        #[arg(long, default_value_t = 256)]
        meta_cache_mib: usize,
        /// Largest object body accepted by PUT
        #[arg(long, default_value_t = 64)]
        max_object_mib: u64,
    },
}

fn size_in_bytes(text: &str) -> Result<u64, String> {
    s3cache::io::parse_size(text).map_err(|e| format!("{e:#}"))
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let terminate = async {
        let _ = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
            .expect("cannot install the SIGTERM handler")
            .recv()
            .await;
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();
    tokio::select! {
        _ = ctrl_c => {}
        _ = terminate => {}
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "s3cache=info".into()),
        )
        .init();

    let cli = Cli::parse();
    match cli.command {
        Commands::Init {
            meta_device,
            data_devices,
            force,
            alloc_unit,
        } => {
            let sb = init_cluster(&meta_device, &data_devices, force, alloc_unit)?;
            println!(
                "Initialized s3cache cluster_id={} (allocation unit {} KiB, redb raw-device metadata)",
                sb.cluster_id,
                sb.alloc_unit / 1024,
            );
            for disk in &sb.data_disks {
                println!(
                    "  disk_id={} total_size={} bytes (usable={} bytes)",
                    disk.disk_id,
                    disk.total_size,
                    disk.usable(sb.alloc_unit)
                );
            }
        }
        Commands::Serve {
            node_id,
            listen,
            advertise_addr,
            meta_device,
            data_devices,
            direct,
            nvme_lock,
            nvme_key,
            lease_ttl_ms,
            gc_grace_ms,
            pending_ttl_ms,
            watermark_high,
            watermark_low,
            slab_size,
            meta_cache_mib,
            max_object_mib,
        } => {
            let node_id = node_id.unwrap_or_else(|| Uuid::new_v4().to_string());
            let cfg = NodeConfig {
                node_id: node_id.clone(),
                advertise_addr: advertise_addr.trim_end_matches('/').to_string(),
                meta_path: meta_device,
                data_paths: data_devices,
                direct,
                use_nvme_lock: nvme_lock,
                nvme_key,
                lease_ttl_ms,
                gc_grace_ms,
                pending_ttl_ms,
                high_watermark: watermark_high,
                low_watermark: watermark_low,
                slab_size,
                meta_cache_bytes: meta_cache_mib * 1024 * 1024,
                max_body_bytes: (max_object_mib * 1024 * 1024) as usize,
            };
            let node = Node::new(cfg)?;
            // Listen before running for leader, so a node that cannot serve never takes over.
            let listener = TcpListener::bind(&listen).await?;
            let (shutdown_tx, shutdown_rx) = watch::channel(false);
            let election_handle = tokio::spawn(node.clone().run_election_loop(shutdown_rx));

            let app = build_router(node);
            info!(node = %node_id, listen = %listen, "s3cache node listening");
            axum::serve(listener, app)
                .with_graceful_shutdown(shutdown_signal())
                .await?;

            // Only once the server has drained may this node release the meta lock: until
            // then it can still be committing on behalf of clients.
            let _ = shutdown_tx.send(true);
            let _ = election_handle.await;
        }
    }
    Ok(())
}
