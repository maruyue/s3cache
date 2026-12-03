use anyhow::{Context, Result, bail};
use std::fs::{File, OpenOptions};
use std::os::fd::AsRawFd;
use std::path::{Path, PathBuf};
use std::process::Command;

/// Pluggable exclusive write lock on the Meta device.
/// - Local dev/test: `FlockLock` (OS advisory exclusive lock on the meta file)
/// - AWS EBS io2 Multi-Attach: `NvmeReservationLock` (hardware Write Exclusive reservation via `nvme-cli`)
pub trait MetaLock: Send + Sync {
    /// Non-blocking attempt to acquire exclusive write ownership of the meta device.
    fn try_acquire(&self) -> Result<bool>;
    /// Release exclusive write ownership.
    fn release(&self) -> Result<()>;
}

/// Local flock-based exclusive lock for single-host multi-process testing.
pub struct FlockLock {
    file: File,
}

impl FlockLock {
    pub fn open(meta_path: &Path) -> Result<Self> {
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .open(meta_path)
            .with_context(|| {
                format!(
                    "failed to open meta path for flock: {}",
                    meta_path.display()
                )
            })?;
        Ok(Self { file })
    }
}

impl MetaLock for FlockLock {
    fn try_acquire(&self) -> Result<bool> {
        let rc = unsafe { libc::flock(self.file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
        if rc == 0 {
            Ok(true)
        } else {
            let err = std::io::Error::last_os_error();
            if err.raw_os_error() == Some(libc::EWOULDBLOCK) {
                Ok(false)
            } else {
                Err(err).context("flock LOCK_EX|LOCK_NB failed")
            }
        }
    }

    fn release(&self) -> Result<()> {
        let rc = unsafe { libc::flock(self.file.as_raw_fd(), libc::LOCK_UN) };
        if rc == 0 {
            Ok(())
        } else {
            Err(std::io::Error::last_os_error()).context("flock LOCK_UN failed")
        }
    }
}

/// AWS EBS io2 Multi-Attach NVMe Reservation (`Write Exclusive`, rtype=1) lock adapter.
/// Requires `nvme-cli` installed on the EC2 host and root/CAP_SYS_ADMIN privileges.
pub struct NvmeReservationLock {
    device: PathBuf,
    reservation_key: u64,
}

impl NvmeReservationLock {
    pub fn new(device: PathBuf, reservation_key: u64) -> Self {
        Self {
            device,
            reservation_key,
        }
    }

    fn run_nvme(&self, args: &[String]) -> Result<std::process::Output> {
        Command::new("nvme")
            .args(args)
            .output()
            .with_context(|| format!("failed to execute `nvme {}`", args.join(" ")))
    }
}

impl MetaLock for NvmeReservationLock {
    fn try_acquire(&self) -> Result<bool> {
        let dev = self.device.to_string_lossy().to_string();
        let key_hex = format!("0x{:016x}", self.reservation_key);

        // 1. Register this node's reservation key (rrega=0: Register)
        let reg = self.run_nvme(&[
            "resv-register".into(),
            dev.clone(),
            "--nrkey".into(),
            key_hex.clone(),
            "--rrega".into(),
            "0".into(),
            "--iekey".into(),
        ])?;
        if !reg.status.success() {
            let stderr = String::from_utf8_lossy(&reg.stderr);
            bail!("nvme resv-register failed: {stderr}");
        }

        // 2. Acquire Write Exclusive (rtype=1, racqa=0: Acquire)
        let acq = self.run_nvme(&[
            "resv-acquire".into(),
            dev,
            "--crkey".into(),
            key_hex,
            "--rtype".into(),
            "1".into(),
            "--racqa".into(),
            "0".into(),
        ])?;
        Ok(acq.status.success())
    }

    fn release(&self) -> Result<()> {
        let dev = self.device.to_string_lossy().to_string();
        let key_hex = format!("0x{:016x}", self.reservation_key);
        let rel = self.run_nvme(&[
            "resv-release".into(),
            dev,
            "--crkey".into(),
            key_hex,
            "--rtype".into(),
            "1".into(),
            "--rrela".into(),
            "0".into(),
        ])?;
        if !rel.status.success() {
            let stderr = String::from_utf8_lossy(&rel.stderr);
            bail!("nvme resv-release failed: {stderr}");
        }
        Ok(())
    }
}
