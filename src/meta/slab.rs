//! Slab allocator and the compact `SLABS` shard codec.
//!
//! Space on the data devices is handed out in slabs. Small objects share a slab of their size
//! class; large objects take a run of whole slabs. The allocator keeps the state of every slab
//! in memory and persists it as compact shards in the `SLABS` table.

use anyhow::{Result, anyhow, bail};
use std::collections::BTreeMap;
use tracing::warn;

use super::{Extent, MetaError};

/// Occupancy of one small-object slab: one bit per slot of its size class, kept inline for
/// the usual case of at most 128 slots.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum Bitset {
    Narrow([u64; 2]),
    Wide(Box<[u64]>),
}

impl Bitset {
    pub(super) fn new(bits: u32) -> Self {
        Self::from_words(vec![0; bits.div_ceil(64) as usize])
    }

    /// A bitset with its first `bits` bits set.
    pub(super) fn full(bits: u32) -> Self {
        let mut set = Self::new(bits);
        for i in 0..bits {
            set.set(i);
        }
        set
    }

    pub(super) fn from_words(words: Vec<u64>) -> Self {
        if words.len() <= 2 {
            let mut narrow = [0; 2];
            narrow[..words.len()].copy_from_slice(&words);
            Self::Narrow(narrow)
        } else {
            Self::Wide(words.into_boxed_slice())
        }
    }

    fn words(&self) -> &[u64] {
        match self {
            Self::Narrow(w) => w,
            Self::Wide(w) => w,
        }
    }

    fn words_mut(&mut self) -> &mut [u64] {
        match self {
            Self::Narrow(w) => w,
            Self::Wide(w) => w,
        }
    }

    pub(super) fn get(&self, i: u32) -> bool {
        self.words()[(i / 64) as usize] >> (i % 64) & 1 == 1
    }

    pub(super) fn set(&mut self, i: u32) {
        self.words_mut()[(i / 64) as usize] |= 1 << (i % 64);
    }

    pub(super) fn clear(&mut self, i: u32) {
        self.words_mut()[(i / 64) as usize] &= !(1 << (i % 64));
    }

    /// The first clear bit below `limit`.
    pub(super) fn first_clear(&self, limit: u32) -> Option<u32> {
        self.words().iter().enumerate().find_map(|(n, &word)| {
            let base = n as u32 * 64;
            if base >= limit {
                return None;
            }
            let width = limit.min(base + 64) - base;
            let mask = if width == 64 {
                u64::MAX
            } else {
                (1 << width) - 1
            };
            let clear = !word & mask;
            (clear != 0).then_some(base + clear.trailing_zeros())
        })
    }

    /// How many bits below `limit` are set.
    pub(super) fn count_set(&self, limit: u32) -> u32 {
        self.words()
            .iter()
            .enumerate()
            .map(|(n, &word)| {
                let base = n as u32 * 64;
                if base >= limit {
                    return 0;
                }
                let width = limit.min(base + 64) - base;
                let mask = if width == 64 {
                    u64::MAX
                } else {
                    (1 << width) - 1
                };
                (word & mask).count_ones()
            })
            .sum()
    }

    /// The first `bytes.len() * 8` bits as little-endian bytes.
    pub(super) fn to_le_bytes(&self, bytes: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(bytes);
        for &word in self.words() {
            let mut encoded = word.to_le_bytes().to_vec();
            let keep = encoded.len().min(bytes - out.len());
            out.extend_from_slice(&encoded.drain(..keep).collect::<Vec<_>>());
        }
        out
    }

    /// A bitset of `bits` bits from `bytes.len() * 8` little-endian bits.
    pub(super) fn from_le_bytes(bits: u32, bytes: &[u8]) -> Self {
        let mut words = Vec::with_capacity(bits.div_ceil(64) as usize);
        for n in 0..bits.div_ceil(64) as usize {
            let mut buf = [0u8; 8];
            let start = n * 8;
            let end = (start + 8).min(bytes.len());
            buf[..end - start].copy_from_slice(&bytes[start..end]);
            words.push(u64::from_le_bytes(buf));
        }
        Self::from_words(words)
    }
}

/// State of one fixed-size slab on a data disk. The same shape is kept in memory and, in a
/// compact encoding, on disk.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum Slab {
    /// Completely unused; can be bound to any size class or merged into a large-object run.
    Free,
    /// Bound to one small-object size class. `free_slots` counts the free slots a whole slab
    /// of this class has on this disk, which a trailing partial slab may cut short.
    Small {
        class: u8,
        free_slots: u32,
        used: Bitset,
    },
    /// First slab of a large object spanning `count` consecutive slabs.
    LargeHead { count: u32 },
    /// Continuation slab of a large object.
    LargeTail,
}

/// Tags of the one-byte header that begins every persisted slab record.
pub(super) const TAG_FREE: u8 = 0x00;
pub(super) const TAG_LARGE_TAIL: u8 = 0x01;
/// Followed by the occupancy bitmap: a small-object slab that still has a free slot.
pub(super) const TAG_SMALL_BITMAP: u8 = 0x02;
/// A small-object slab whose slots are all taken; the rest of the byte is the class.
pub(super) const TAG_SMALL_FULL: u8 = 0x20;
/// A large object of 1 to 64 slabs; the rest of the byte is its slab count minus one.
pub(super) const TAG_LARGE_HEAD: u8 = 0x40;
/// A large object of more than 64 slabs; followed by its slab count as a `u32`.
pub(super) const TAG_LARGE_LONG: u8 = 0x80;
/// Small-object size classes are numbered from 0 up to this many minus one.
pub(super) const MAX_CLASSES: u8 = TAG_SMALL_FULL - TAG_SMALL_BITMAP;
/// The largest run of slabs a `TAG_LARGE_HEAD` record can describe.
const MAX_SHORT_RUN: u32 = (TAG_LARGE_LONG - TAG_LARGE_HEAD) as u32;

/// Everything that decides how a data disk is cut into slabs and how a slab is described on
/// disk. It follows from the allocation unit and the slab size, which are the same on every
/// node, and is therefore never persisted as a whole.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct SlabGeometry {
    alloc_unit: u64,
    pub(super) slab_size: u64,
    /// Slabs described by one `SLABS` row.
    pub(super) shard_slabs: u32,
}

impl SlabGeometry {
    pub(super) fn new(alloc_unit: u64, slab_size: u64) -> Result<Self> {
        let ratio = slab_size / alloc_unit;
        if slab_size < 2 * alloc_unit
            || !slab_size.is_multiple_of(alloc_unit)
            || !ratio.is_power_of_two()
        {
            bail!(
                "slab size ({slab_size}) must be a power-of-two multiple of the allocation unit ({alloc_unit}) and at least twice it"
            );
        }
        if ratio > 1 << MAX_CLASSES {
            bail!(
                "slab size ({slab_size}) is more than 2^{MAX_CLASSES} times the allocation unit ({alloc_unit})"
            );
        }
        let geo = Self {
            alloc_unit,
            slab_size,
            shard_slabs: 0,
        };
        // A shard holds about 8 KiB however large one slab's record can be, so that
        // updating it costs a page or two however small the objects are.
        let longest = 1 + geo.bitmap_bytes(0);
        let shard_slabs = (8192 / longest).clamp(64, 2048) as u32;
        Ok(Self { shard_slabs, ..geo })
    }

    /// Number of small-object size classes: slot sizes of `alloc_unit * 2^class`, each at
    /// most half a slab.
    pub(super) fn classes(&self) -> u8 {
        (self.slab_size / self.alloc_unit).trailing_zeros() as u8
    }

    pub(super) fn slot_size(&self, class: u8) -> u64 {
        self.alloc_unit << class
    }

    /// Slots a whole slab holds for `class`.
    pub(super) fn slots(&self, class: u8) -> u32 {
        (self.slab_size / self.slot_size(class)) as u32
    }

    pub(super) fn bitmap_bytes(&self, class: u8) -> usize {
        self.slots(class).div_ceil(8) as usize
    }

    /// The size class of an extent of `alloc_len` bytes, or `None` for a large object.
    pub(super) fn class_of(&self, alloc_len: u64) -> Option<u8> {
        debug_assert!(alloc_len.is_multiple_of(self.alloc_unit));
        (alloc_len < self.slab_size).then(|| (alloc_len / self.alloc_unit).trailing_zeros() as u8)
    }

    /// Slots of `class` that fit in slab `idx` of the disk range `[start, end)`. A trailing
    /// partial slab holds fewer, and what is left over in it is unusable.
    pub(super) fn usable_slots(&self, start: u64, end: u64, idx: usize, class: u8) -> u32 {
        let slab_len = end
            .saturating_sub(start + idx as u64 * self.slab_size)
            .min(self.slab_size);
        self.slots(class)
            .min((slab_len / self.slot_size(class)) as u32)
    }
}

pub(super) fn slabs_in(start: u64, end: u64, slab_size: u64) -> usize {
    end.saturating_sub(start).div_ceil(slab_size) as usize
}

/// Append the persisted form of `slab`: one byte, plus a bitmap for a small-object slab
/// that is not known to be full from the slab's size alone.
///
/// A slab whose slots are all taken is one byte only when it is a whole slab
/// (`whole`). A slab cut short by the end of the disk keeps its bitmap, because the disk may
/// grow and give it slots that are free; "full" would be read as those being taken too.
pub(super) fn encode_record(slab: &Slab, geo: &SlabGeometry, whole: bool, out: &mut Vec<u8>) {
    match slab {
        Slab::Free => out.push(TAG_FREE),
        Slab::LargeTail => out.push(TAG_LARGE_TAIL),
        Slab::LargeHead { count } => match count {
            1..=MAX_SHORT_RUN => out.push(TAG_LARGE_HEAD + (count - 1) as u8),
            count => {
                out.push(TAG_LARGE_LONG);
                out.extend_from_slice(&count.to_le_bytes());
            }
        },
        Slab::Small {
            class,
            free_slots,
            used,
        } => {
            if *free_slots == 0 && whole {
                out.push(TAG_SMALL_FULL + class);
            } else {
                out.push(TAG_SMALL_BITMAP + class);
                out.extend_from_slice(&used.to_le_bytes(geo.bitmap_bytes(*class)));
            }
        }
    }
}

/// Encode the slabs of one shard. `usable` tells how many slots of a class fit in each of
/// them, which says whether a slab is whole.
pub(super) fn encode_shard(
    slabs: &[Slab],
    geo: &SlabGeometry,
    usable: &impl Fn(usize, u8) -> u32,
) -> Vec<u8> {
    let mut out = Vec::new();
    for (i, slab) in slabs.iter().enumerate() {
        let whole = match slab {
            Slab::Small { class, .. } => usable(i, *class) == geo.slots(*class),
            _ => false,
        };
        encode_record(slab, geo, whole, &mut out);
    }
    out
}

/// Decode one record from the front of `bytes`, returning how many bytes it took.
fn decode_record(bytes: &[u8], geo: &SlabGeometry) -> Result<(Slab, usize), MetaError> {
    let corrupt = |what: &str| MetaError::Internal(anyhow!("corrupt slab record: {what}"));
    let Some((&tag, rest)) = bytes.split_first() else {
        return Err(corrupt("it is empty"));
    };
    let class = |base: u8| -> Result<u8, MetaError> {
        let class = tag - base;
        if class >= geo.classes() {
            return Err(corrupt("the size class does not exist for this slab size"));
        }
        Ok(class)
    };
    Ok(match tag {
        TAG_FREE => (Slab::Free, 1),
        TAG_LARGE_TAIL => (Slab::LargeTail, 1),
        TAG_LARGE_LONG => {
            let count = rest
                .first_chunk::<4>()
                .ok_or_else(|| corrupt("a long run ends early"))?;
            let count = u32::from_le_bytes(*count);
            if count <= MAX_SHORT_RUN {
                return Err(corrupt("a short run is written in the long form"));
            }
            (Slab::LargeHead { count }, 5)
        }
        TAG_LARGE_HEAD.. => (
            Slab::LargeHead {
                count: (tag - TAG_LARGE_HEAD) as u32 + 1,
            },
            1,
        ),
        TAG_SMALL_FULL.. => {
            let class = class(TAG_SMALL_FULL)?;
            (
                Slab::Small {
                    class,
                    free_slots: 0,
                    used: Bitset::full(geo.slots(class)),
                },
                1,
            )
        }
        _ => {
            let class = class(TAG_SMALL_BITMAP)?;
            let len = geo.bitmap_bytes(class);
            let bitmap = rest
                .get(..len)
                .ok_or_else(|| corrupt("the occupancy bitmap ends early"))?;
            (
                Slab::Small {
                    class,
                    free_slots: 0,
                    used: Bitset::from_le_bytes(geo.slots(class), bitmap),
                },
                1 + len,
            )
        }
    })
}

/// Decode a persisted shard: the slabs of one disk from `shard * shard_slabs` on, in order.
/// A shard with fewer records than `count` slabs belongs to a disk that has grown since it
/// was written; the slabs missing from it are free.
pub(super) fn decode_shard(
    bytes: &[u8],
    geo: &SlabGeometry,
    count: u32,
    usable: &impl Fn(usize, u8) -> u32,
) -> Result<Vec<Slab>, MetaError> {
    let mut slabs = Vec::with_capacity(count as usize);
    let mut rest = bytes;
    while !rest.is_empty() {
        if slabs.len() >= count as usize {
            return Err(MetaError::Internal(anyhow!(
                "corrupt slab shard: more slabs than the data disk holds"
            )));
        }
        let (slab, used) = decode_record(rest, geo)?;
        rest = &rest[used..];
        slabs.push(match slab {
            // The free count follows from the disk's size, which may have changed since the
            // shard was written; a slab with nothing in it is free.
            Slab::Small { class, used, .. } => {
                let n = usable(slabs.len(), class);
                if used.count_set(geo.slots(class)) > n {
                    return Err(MetaError::Internal(anyhow!(
                        "corrupt slab shard: slab {} holds slots it does not have",
                        slabs.len()
                    )));
                }
                let free = n - used.count_set(n);
                if free == n {
                    Slab::Free
                } else {
                    Slab::Small {
                        class,
                        free_slots: free,
                        used,
                    }
                }
            }
            other => other,
        });
    }
    Ok(slabs)
}

/// Mark the slot an extent of `alloc_len` bytes takes at `offset` as occupied, or free
/// again, in `slabs`, the slab array of one disk or of one shard of it. `offset` is relative
/// to the start of `slabs[0]`, and `usable` tells how many slots of a class fit in a slab.
///
/// Returns whether the slab has nothing left in it afterwards. `Err` means the extent and
/// the slab array disagree, which only damaged metadata can cause; the caller must then
/// leave the array alone.
pub(super) fn set_slot_occupied(
    slabs: &mut [Slab],
    geo: &SlabGeometry,
    offset: u64,
    alloc_len: u64,
    usable: &impl Fn(usize, u8) -> u32,
    occupied: bool,
) -> Result<bool, MetaError> {
    let slab_size = geo.slab_size;
    let idx = (offset / slab_size) as usize;
    let in_slab = offset % slab_size;
    let class = geo
        .class_of(alloc_len)
        .expect("a small extent, as decided by the caller");
    let slot_size = geo.slot_size(class);
    let impossible = |what: &str| {
        MetaError::Internal(anyhow!(
            "slab {idx} {what} for an extent of {alloc_len} bytes at offset {in_slab} in the slab"
        ))
    };
    if !in_slab.is_multiple_of(slot_size) {
        return Err(impossible(
            "is misplaced: a slot starts at a multiple of its size",
        ));
    }
    let slot = (in_slab / slot_size) as u32;
    let Some(first) = slabs.get_mut(idx) else {
        return Err(impossible("does not exist,"));
    };
    let emptied = match first {
        slab @ Slab::Free => {
            if !occupied {
                return Err(impossible("is free already"));
            }
            let n = usable(idx, class);
            if slot >= n {
                return Err(impossible("has no such slot"));
            }
            let mut used = Bitset::new(geo.slots(class));
            used.set(slot);
            *slab = Slab::Small {
                class,
                free_slots: n - 1,
                used,
            };
            false
        }
        Slab::Small {
            class: bound,
            free_slots,
            used,
        } => {
            if *bound != class {
                return Err(impossible("belongs to another size class"));
            }
            if occupied {
                if used.get(slot) {
                    return Err(impossible("has that slot occupied already"));
                }
                used.set(slot);
                *free_slots -= 1;
                false
            } else {
                if !used.get(slot) {
                    return Err(impossible("has that slot free already"));
                }
                used.clear(slot);
                *free_slots += 1;
                *free_slots == usable(idx, class)
            }
        }
        _ => return Err(impossible("is not a small-object slab")),
    };
    if emptied {
        slabs[idx] = Slab::Free;
    }
    Ok(emptied)
}

/// Mark `run_len` consecutive slabs of a large object as occupied, or free again, from slab
/// `idx` of `slabs`. The object has `count` slabs in all and `head` says whether its first
/// slab is among them: a large object may run from one shard into the next, and each shard
/// holds only the part of it that lies inside.
pub(super) fn set_large_run(
    slabs: &mut [Slab],
    idx: usize,
    count: u32,
    run_len: usize,
    head: bool,
    occupied: bool,
) -> Result<(), MetaError> {
    let impossible = |what: &str| {
        MetaError::Internal(anyhow!(
            "slab {idx} {what} for a run of {run_len} slabs of a large object of {count} slabs"
        ))
    };
    if run_len == 0 {
        return Ok(());
    }
    let Some(run) = slabs.get_mut(idx..idx + run_len) else {
        return Err(impossible(
            "is not there: the run ends past the slabs given,",
        ));
    };
    let first = if head {
        Slab::LargeHead { count }
    } else {
        Slab::LargeTail
    };
    if occupied {
        if run.iter().any(|s| *s != Slab::Free) {
            return Err(impossible("cannot be taken: the space is in use already"));
        }
        run[0] = first;
        run[1..].fill(Slab::LargeTail);
    } else {
        if run[0] != first || run[1..].iter().any(|s| *s != Slab::LargeTail) {
            return Err(impossible("does not hold such an object"));
        }
        run.fill(Slab::Free);
    }
    Ok(())
}

/// A slab that is on no size class's list of slabs with a free slot.
pub(super) const NOT_LISTED: u32 = u32::MAX;

/// Free-space bookkeeping for one data disk, cut into slabs of one size.
///
/// Finding space does not depend on how many slabs the disk has. The slabs of a size class
/// that still have a free slot are on that class's list, and whole free slabs are kept as
/// runs of consecutive slabs. Both are rebuilt from the slab array when a leader takes over.
#[derive(Debug)]
pub(super) struct SlabAllocator {
    pub(super) disk_id: u32,
    pub(super) start: u64,
    pub(super) end: u64,
    pub(super) geo: SlabGeometry,
    pub(super) slabs: Vec<Slab>,
    pub(super) free_bytes: u64,
    /// For each size class, the slabs bound to it that have a free slot.
    pub(super) class_free: Vec<Vec<u32>>,
    /// Where each slab sits in its class's list, or [`NOT_LISTED`].
    listed_at: Vec<u32>,
    /// Runs of consecutive free slabs, by the slab they start with and how many they hold.
    runs: BTreeMap<u32, u32>,
    /// The same runs for large objects: by how many whole slabs a large object can take
    /// from the run, then by where the run starts.
    by_len: BTreeMap<(u32, u32), ()>,
}

impl SlabAllocator {
    pub(super) fn new(disk_id: u32, start: u64, end: u64, geo: SlabGeometry) -> Self {
        let n = slabs_in(start, end, geo.slab_size);
        let mut allocator = Self {
            disk_id,
            start,
            end,
            geo,
            free_bytes: end.saturating_sub(start),
            slabs: vec![Slab::Free; n],
            class_free: vec![Vec::new(); usize::from(geo.classes())],
            listed_at: vec![NOT_LISTED; n],
            runs: BTreeMap::new(),
            by_len: BTreeMap::new(),
        };
        if n > 0 {
            allocator.insert_run(0, n as u32);
        }
        allocator
    }

    fn slab_start(&self, idx: usize) -> u64 {
        self.start + idx as u64 * self.geo.slab_size
    }

    fn slab_len(&self, idx: usize) -> u64 {
        (self.end - self.slab_start(idx)).min(self.geo.slab_size)
    }

    pub(super) fn usable_slots(&self, idx: usize, class: u8) -> u32 {
        self.geo.usable_slots(self.start, self.end, idx, class)
    }

    /// The slab an offset on this disk falls in, and the shard that describes it.
    pub(super) fn locate(&self, offset: u64) -> (usize, u32) {
        let idx = (offset - self.start) / self.geo.slab_size;
        (idx as usize, (idx / self.geo.shard_slabs as u64) as u32)
    }

    /// Slabs of this disk that shard number `shard` describes.
    pub(super) fn shard_count(&self, shard: u32) -> u32 {
        let beyond =
            (self.slabs.len() as u64).saturating_sub(shard as u64 * self.geo.shard_slabs as u64);
        self.geo.shard_slabs.min(beyond as u32)
    }

    /// Take over the slabs a persisted shard describes. The lists and runs are left as
    /// they were; [`Self::rebuild`] brings them in line once every shard is in.
    pub(super) fn restore_shard(&mut self, shard: u32, bytes: &[u8]) -> Result<(), MetaError> {
        let first = shard as usize * self.geo.shard_slabs as usize;
        let count = self.shard_count(shard);
        if count == 0 {
            warn!(
                disk_id = self.disk_id,
                shard, "ignoring a persisted slab shard beyond the end of the data device"
            );
            return Ok(());
        }
        let (start, end, geo) = (self.start, self.end, self.geo);
        let slabs = decode_shard(bytes, &geo, count, &|i, class| {
            geo.usable_slots(start, end, first + i, class)
        })?;
        self.slabs[first..first + slabs.len()].clone_from_slice(&slabs);
        Ok(())
    }

    /// Derive everything from the slab array, as a new leader has to: the free bytes, the
    /// lists and the runs.
    pub(super) fn rebuild(&mut self) {
        for list in &mut self.class_free {
            list.clear();
        }
        self.listed_at.fill(NOT_LISTED);
        self.runs.clear();
        self.by_len.clear();
        let n = self.slabs.len();
        let mut i = 0;
        while i < n {
            let mut run = None;
            let listed = match &self.slabs[i] {
                Slab::Free => {
                    let start = i;
                    while i < n && self.slabs[i] == Slab::Free {
                        i += 1;
                    }
                    run = Some((start, i));
                    None
                }
                Slab::Small {
                    class, free_slots, ..
                } if *free_slots > 0 => Some(*class),
                _ => {
                    i += 1;
                    None
                }
            };
            if let Some(class) = listed {
                self.push_class(i, class);
                i += 1;
            }
            if let Some((start, end)) = run {
                self.insert_run(start as u32, (end - start) as u32);
            }
        }
        self.recount_free();
        self.check();
    }

    /// Derive `free_bytes` from the slab array.
    fn recount_free(&mut self) {
        self.free_bytes = self
            .slabs
            .iter()
            .enumerate()
            .map(|(i, slab)| match slab {
                Slab::Free => self.slab_len(i),
                Slab::Small {
                    class, free_slots, ..
                } => *free_slots as u64 * self.geo.slot_size(*class),
                Slab::LargeHead { .. } | Slab::LargeTail => 0,
            })
            .sum();
    }

    // ---- Lists and runs ----

    /// Put slab `idx` on the list of its class, at the end.
    fn push_class(&mut self, idx: usize, class: u8) {
        debug_assert_eq!(self.listed_at[idx], NOT_LISTED);
        let list = &mut self.class_free[usize::from(class)];
        self.listed_at[idx] = list.len() as u32;
        list.push(idx as u32);
    }

    /// Take slab `idx` off the list of its class, moving the last entry into its place.
    fn unlist_class(&mut self, idx: usize, class: u8) {
        let pos = std::mem::replace(&mut self.listed_at[idx], NOT_LISTED);
        debug_assert_ne!(pos, NOT_LISTED);
        let list = &mut self.class_free[usize::from(class)];
        if let Some(last) = list.pop()
            && last as usize != idx
        {
            list[pos as usize] = last;
            self.listed_at[last as usize] = pos;
        }
    }

    /// How many slabs a large object can take from a run of `len` slabs starting at
    /// `start`: a slab cut short by the end of the disk is not one of them.
    fn whole_slabs(&self, start: u32, len: u32) -> u32 {
        let last = start as usize + len as usize - 1;
        len - u32::from(last + 1 == self.slabs.len() && self.slab_len(last) < self.geo.slab_size)
    }

    fn insert_run(&mut self, start: u32, len: u32) {
        let previous = self.runs.insert(start, len);
        debug_assert!(previous.is_none() && len > 0);
        let whole = self.whole_slabs(start, len);
        if whole > 0 {
            self.by_len.insert((whole, start), ());
        }
    }

    /// Forget a run. It has to be forgotten before the disk grows or its slabs change,
    /// because both decide how many whole slabs the run holds.
    fn remove_run(&mut self, start: u32, len: u32) {
        let removed = self.runs.remove(&start);
        debug_assert_eq!(removed, Some(len));
        let whole = self.whole_slabs(start, len);
        if whole > 0 {
            let removed = self.by_len.remove(&(whole, start));
            debug_assert!(removed.is_some());
        }
    }

    /// Record that slabs `[start, start + len)` are free, joining the runs around them.
    /// The caller has made them free in the slab array already.
    fn free_range(&mut self, start: usize, len: usize) {
        debug_assert!(len > 0);
        let (mut start, mut len) = (start as u32, len as u32);
        // A free slab right before the range is the last slab of the run ending there.
        if start > 0 && self.slabs[start as usize - 1] == Slab::Free {
            let (before, before_len) = self
                .runs
                .range(..start)
                .next_back()
                .map(|(a, b)| (*a, *b))
                .expect("a free slab belongs to a run");
            debug_assert_eq!(before + before_len, start);
            self.remove_run(before, before_len);
            start = before;
            len += before_len;
        }
        let after = start + len;
        if let Some((&next, &next_len)) = self.runs.range(after..).next()
            && next == after
        {
            self.remove_run(next, next_len);
            len += next_len;
        }
        self.insert_run(start, len);
    }

    /// Take the first `count` slabs of the run that starts at `start`. The caller makes
    /// them something other than free.
    fn take_front(&mut self, start: u32, count: usize) {
        let len = self
            .runs
            .get(&start)
            .copied()
            .expect("a free slab belongs to a run");
        debug_assert!(len as usize >= count);
        self.remove_run(start, len);
        if len as usize > count {
            self.insert_run(start + count as u32, len - count as u32);
        }
    }

    // ---- Allocation ----

    /// Allocate one extent of `need` bytes, already rounded by [`slab_alloc_len`].
    pub(super) fn alloc(&mut self, need: u64) -> Option<Extent> {
        match self.geo.class_of(need) {
            Some(class) => self.alloc_small(class),
            None => self.alloc_large(need),
        }
    }

    fn alloc_small(&mut self, class: u8) -> Option<Extent> {
        let slot_size = self.geo.slot_size(class);
        let (idx, slot, more) = match self.class_free[usize::from(class)].pop() {
            // 1. The last slab of this class that got a free slot back.
            Some(listed) => {
                let idx = listed as usize;
                debug_assert!(matches!(
                    self.slabs[idx],
                    Slab::Small {
                        class: bound,
                        free_slots,
                        ..
                    } if bound == class && free_slots > 0
                ));
                let n = self.usable_slots(idx, class);
                let Slab::Small {
                    used, free_slots, ..
                } = &mut self.slabs[idx]
                else {
                    unreachable!("a slab taken from the list of its class");
                };
                let slot = used.first_clear(n).expect("a listed slab has a free slot");
                used.set(slot);
                *free_slots -= 1;
                (idx, slot as u64, *free_slots > 0)
            }
            // 2. A free slab that can hold at least one slot of this class.
            None => {
                let (&start, _) = self.runs.first_key_value()?;
                let idx = start as usize;
                let n = self.usable_slots(idx, class);
                if n == 0 {
                    return None;
                }
                self.take_front(start, 1);
                let mut used = Bitset::new(self.geo.slots(class));
                used.set(0);
                // Whatever a partial slab leaves over beyond its last slot is unusable from
                // now on.
                self.free_bytes -= self.slab_len(idx) - (n - 1) as u64 * slot_size;
                self.slabs[idx] = Slab::Small {
                    class,
                    free_slots: n - 1,
                    used,
                };
                if n > 1 {
                    self.push_class(idx, class);
                }
                let extent = self.extent(idx, 0, slot_size);
                self.check();
                return Some(extent);
            }
        };
        self.free_bytes -= slot_size;
        if more {
            let list = &mut self.class_free[usize::from(class)];
            self.listed_at[idx] = list.len() as u32;
            list.push(idx as u32);
        } else {
            self.listed_at[idx] = NOT_LISTED;
        }
        let extent = self.extent(idx, slot * slot_size, slot_size);
        self.check();
        Some(extent)
    }

    pub(super) fn extent(&self, idx: usize, offset: u64, len: u64) -> Extent {
        Extent {
            disk_id: self.disk_id,
            offset: self.slab_start(idx) + offset,
            alloc_len: len,
        }
    }

    fn alloc_large(&mut self, need: u64) -> Option<Extent> {
        let count = (need / self.geo.slab_size) as u32;
        // The shortest run that holds the object, so that long runs stay whole for longer
        // objects; among equals the one lowest on the disk.
        let &(_, start) = self.by_len.range((count, 0)..).next()?.0;
        let idx = start as usize;
        self.take_front(start, count as usize);
        self.slabs[idx] = Slab::LargeHead { count };
        self.slabs[idx + 1..idx + count as usize].fill(Slab::LargeTail);
        self.free_bytes -= need;
        let extent = self.extent(idx, 0, need);
        self.check();
        Some(extent)
    }

    /// Give an extent back. `Err` means the extent and the allocator disagree, which only
    /// damaged metadata can cause.
    pub(super) fn release(&mut self, offset: u64, len: u64) -> Result<(), MetaError> {
        let (idx, _) = self.locate(offset);
        let (start, end, geo) = (self.start, self.end, self.geo);
        match geo.class_of(len) {
            // Every slab the object spanned is free again.
            None => {
                let count = (len / geo.slab_size) as usize;
                if !(offset - start).is_multiple_of(geo.slab_size)
                    || !len.is_multiple_of(geo.slab_size)
                {
                    return Err(MetaError::Internal(anyhow!(
                        "an extent of {len} bytes at offset {offset} is not a whole number of slabs"
                    )));
                }
                set_large_run(&mut self.slabs, idx, count as u32, count, true, false)?;
                self.free_range(idx, count);
                self.free_bytes += len;
            }
            Some(class) => {
                let (held, listed) = match &self.slabs[idx] {
                    Slab::Small { free_slots, .. } => {
                        (*free_slots as u64 * geo.slot_size(class), *free_slots > 0)
                    }
                    _ => (0, false),
                };
                let emptied = set_slot_occupied(
                    &mut self.slabs,
                    &geo,
                    offset - start,
                    len,
                    &|i, class| geo.usable_slots(start, end, i, class),
                    false,
                )?;
                if emptied {
                    // While the slab was bound to a class its leftover space was not free;
                    // it is again now that the slab as a whole is free.
                    if listed {
                        self.unlist_class(idx, class);
                    }
                    self.free_range(idx, 1);
                    self.free_bytes += self.slab_len(idx) - held;
                } else {
                    if !listed {
                        self.push_class(idx, class);
                    }
                    self.free_bytes += geo.slot_size(class);
                }
            }
        }
        self.check();
        Ok(())
    }

    /// Take note that the data device grew to `new_end`. Slabs that appear are free, and a
    /// slab that was cut short gains slots; neither needs persisting, since a shard only
    /// lists occupied slots and what is absent from it is free.
    pub(super) fn grow(&mut self, new_end: u64) {
        if new_end <= self.end {
            return;
        }
        let slab_size = self.geo.slab_size;
        let (old_end, old_len) = (self.end, self.slabs.len());
        // The run ending at the old end of the disk changes shape, if there is one: it
        // takes in the slabs that appear, and the slab cut short may become whole.
        let tail = if old_len > 0 && self.slabs[old_len - 1] == Slab::Free {
            let (start, len) = self
                .runs
                .range(..old_len as u32)
                .next_back()
                .map(|(a, b)| (*a, *b))
                .expect("a free slab belongs to a run");
            debug_assert_eq!(start as usize + len as usize, old_len);
            self.remove_run(start, len);
            Some(start as usize)
        } else {
            None
        };
        self.end = new_end;

        let cut = !(old_end - self.start).is_multiple_of(slab_size);
        if cut && let Some(last) = old_len.checked_sub(1) {
            // Of the growth, this much fell into the slab that was cut short; the rest
            // belongs to slabs that appeared and is counted as they are added.
            let into_cut = (self.slab_start(last) + slab_size).min(new_end) - old_end;
            let mut freed_slot = None;
            match &mut self.slabs[last] {
                Slab::Free => self.free_bytes += into_cut,
                Slab::Small {
                    class, free_slots, ..
                } => {
                    let gained = self.geo.usable_slots(self.start, new_end, last, *class)
                        - self.geo.usable_slots(self.start, old_end, last, *class);
                    if *free_slots == 0 {
                        freed_slot = Some(*class);
                    }
                    *free_slots += gained;
                    self.free_bytes += gained as u64 * self.geo.slot_size(*class);
                }
                Slab::LargeHead { .. } | Slab::LargeTail => {}
            }
            if let Some(class) = freed_slot {
                self.push_class(last, class);
            }
        }

        let new_len = slabs_in(self.start, new_end, slab_size);
        for idx in old_len..new_len {
            self.free_bytes += self.slab_len(idx);
        }
        self.slabs.resize(new_len, Slab::Free);
        self.listed_at.resize(new_len, NOT_LISTED);
        let (first, len) = match tail {
            Some(first) => (first, new_len - first),
            None => (old_len, new_len - old_len),
        };
        if len > 0 {
            self.free_range(first, len);
        }
        self.check();
    }

    /// The largest extent a single allocation could return from this disk right now.
    pub(super) fn largest_free(&self) -> u64 {
        let mut best = 0u64;
        // A large object, in the longest run.
        if let Some(&(whole, _)) = self.by_len.keys().next_back() {
            best = whole as u64 * self.geo.slab_size;
        }
        // The slab cut short by the end of the disk, when it is free.
        if let Some((start, len)) = self.runs.iter().next_back().map(|(a, b)| (*a, *b))
            && (start + len) as usize == self.slabs.len()
        {
            best = best.max(self.slab_len(self.slabs.len() - 1));
        }
        // A small object, in a class that has a slab with a free slot.
        for (class, list) in self.class_free.iter().enumerate() {
            if !list.is_empty() {
                best = best.max(self.geo.slot_size(class as u8));
            }
        }
        best
    }

    /// Make sure the lists and the runs describe the slab array, and that the free bytes
    /// follow from it. It walks every slab, so debug builds only.
    #[cfg(debug_assertions)]
    fn check(&self) {
        use Slab::{Free, LargeHead, LargeTail, Small};

        let mut covered_until = None;
        let mut in_runs = 0usize;
        for (&start, &len) in &self.runs {
            assert!(len > 0, "an empty run at slab {start}");
            assert!(
                (start + len) as usize <= self.slabs.len(),
                "run at {start} ends past the disk"
            );
            if let Some(until) = covered_until {
                assert!(start > until, "runs at {until} and {start} are not joined");
            }
            for i in start as usize..(start + len) as usize {
                assert_eq!(self.slabs[i], Free, "slab {i} is in a run but is not free");
            }
            in_runs += len as usize;
            covered_until = Some(start + len);
        }
        let free = self.slabs.iter().filter(|slab| **slab == Free).count();
        assert_eq!(in_runs, free, "not every free slab is in a run");

        assert_eq!(
            self.by_len.len(),
            self.runs
                .iter()
                .filter(|(start, len)| self.whole_slabs(**start, **len) > 0)
                .count(),
            "the runs for large objects are not the runs"
        );
        for &(whole, start) in self.by_len.keys() {
            let len = self.runs[&start];
            assert_eq!(whole, self.whole_slabs(start, len), "run at {start}");
        }

        for (i, slab) in self.slabs.iter().enumerate() {
            match slab {
                Small {
                    class, free_slots, ..
                } if *free_slots > 0 => {
                    let pos = self.listed_at[i];
                    assert_ne!(
                        pos, NOT_LISTED,
                        "slab {i} has a free slot but is on no list"
                    );
                    assert_eq!(
                        self.class_free[usize::from(*class)][pos as usize],
                        i as u32,
                        "slab {i} is not where it says it is"
                    );
                }
                _ => assert_eq!(self.listed_at[i], NOT_LISTED, "slab {i} is on a list"),
            }
        }
        for (class, list) in self.class_free.iter().enumerate() {
            for (pos, &idx) in list.iter().enumerate() {
                assert!(matches!(
                    self.slabs[idx as usize],
                    Small {
                        class: bound,
                        free_slots,
                        ..
                    } if usize::from(bound) == class && free_slots > 0
                ));
                assert_eq!(self.listed_at[idx as usize], pos as u32);
            }
        }

        let free_bytes: u64 = self
            .slabs
            .iter()
            .enumerate()
            .map(|(i, slab)| match slab {
                Free => self.slab_len(i),
                Small {
                    class, free_slots, ..
                } => *free_slots as u64 * self.geo.slot_size(*class),
                LargeHead { .. } | LargeTail => 0,
            })
            .sum();
        assert_eq!(
            free_bytes, self.free_bytes,
            "the free bytes do not follow from the slabs"
        );
    }

    #[cfg(not(debug_assertions))]
    fn check(&self) {}
}
