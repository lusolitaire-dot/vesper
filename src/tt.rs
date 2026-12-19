//! Lockless transposition table: 64-byte buckets of four 16-byte atomic entries.
//!
//! Each slot stores `(key ^ data)` and `data` as two `AtomicU64`s (Stockfish's
//! XOR trick), giving torn-read-free 64-bit key verification across SMP threads
//! with zero locks.

use crate::types::Move;
use std::sync::atomic::{AtomicU64, AtomicU8, Ordering};

pub const BOUND_EXACT: u8 = 0;
pub const BOUND_LOWER: u8 = 1;
pub const BOUND_UPPER: u8 = 2;

#[derive(Copy, Clone, Default)]
pub struct Entry {
    pub mv: u16,
    pub score: i16,
    pub eval: i16,
    pub depth: i8,
    pub bound: u8,
    pub tt_pv: bool,
    pub gen: u8,
}

impl Entry {
    #[inline]
    pub fn get_move(&self) -> Move {
        Move(self.mv)
    }

    #[inline]
    fn pack(mv: u16, score: i16, eval: i16, depth: i8, bound: u8, tt_pv: bool, gen: u8) -> u64 {
        let bound_gen = (bound & 0x03) | ((tt_pv as u8) << 2) | ((gen & 0x1F) << 3);
        (mv as u64)
            | ((score as u16 as u64) << 16)
            | ((eval as u16 as u64) << 32)
            | ((depth as u8 as u64) << 48)
            | ((bound_gen as u64) << 56)
    }

    #[inline]
    fn unpack(data: u64) -> Entry {
        let bound_gen = (data >> 56) as u8;
        Entry {
            mv: data as u16,
            score: (data >> 16) as u16 as i16,
            eval: (data >> 32) as u16 as i16,
            depth: (data >> 48) as u8 as i8,
            bound: bound_gen & 0x03,
            tt_pv: (bound_gen & 0x04) != 0,
            gen: bound_gen >> 3,
        }
    }
}

#[repr(C)]
struct AtomicEntry {
    key_xor: AtomicU64,
    data: AtomicU64,
}

impl Default for AtomicEntry {
    fn default() -> Self {
        AtomicEntry {
            key_xor: AtomicU64::new(0),
            data: AtomicU64::new(0),
        }
    }
}

#[repr(C, align(64))]
#[derive(Default)]
pub struct Bucket {
    entries: [AtomicEntry; 4],
}

pub struct TT {
    buckets: Vec<Bucket>,
    mask: usize,
    gen: AtomicU8,
}

impl TT {
    pub fn new(mb: usize) -> TT {
        let bytes = mb.max(1) * 1024 * 1024;
        let count = (bytes / std::mem::size_of::<Bucket>()).max(1).next_power_of_two();
        let mut buckets = Vec::with_capacity(count);
        buckets.resize_with(count, Bucket::default);
        TT {
            buckets,
            mask: count - 1,
            gen: AtomicU8::new(0),
        }
    }

    #[inline]
    fn index(&self, key: u64) -> usize {
        (key as usize) & self.mask
    }

    #[inline]
    pub fn prefetch(&self, key: u64) {
        let ptr = unsafe { self.buckets.as_ptr().add(self.index(key)) as *const u8 };
        #[cfg(target_arch = "aarch64")]
        unsafe {
            std::arch::asm!("prfm pldl1keep, [{p}]", p = in(reg) ptr, options(nostack, readonly, preserves_flags));
        }
        #[cfg(target_arch = "x86_64")]
        unsafe {
            std::arch::x86_64::_mm_prefetch(ptr as *const i8, std::arch::x86_64::_MM_HINT_T0);
        }
        let _ = ptr;
    }

    #[inline]
    pub fn probe(&self, key: u64) -> Option<Entry> {
        let bucket = &self.buckets[self.index(key)];
        for e in bucket.entries.iter() {
            let d = e.data.load(Ordering::Relaxed);
            if d != 0 && (e.key_xor.load(Ordering::Relaxed) ^ d) == key {
                return Some(Entry::unpack(d));
            }
        }
        None
    }

    #[inline]
    pub fn probe_move(&self, key: u64) -> Move {
        self.probe(key).map(|e| e.get_move()).unwrap_or(Move::NULL)
    }

    pub fn store(
        &self,
        key: u64,
        mv: Move,
        score: i32,
        eval: i32,
        depth: i32,
        bound: u8,
        tt_pv: bool,
    ) {
        self.store_inner(key, mv, score, eval, depth, bound, tt_pv, false);
    }

    /// Qsearch (depth-0) store: only into empty/same-key/shallow (depth<=1)
    /// slots, so qsearch floods cannot evict deep PV entries.
    pub fn store_qsearch(
        &self,
        key: u64,
        mv: Move,
        score: i32,
        eval: i32,
        bound: u8,
    ) {
        self.store_inner(key, mv, score, eval, 0, bound, false, true);
    }

    fn store_inner(
        &self,
        key: u64,
        mv: Move,
        score: i32,
        eval: i32,
        depth: i32,
        bound: u8,
        tt_pv: bool,
        qsearch_only: bool,
    ) {
        let idx = self.index(key);
        let bucket = &self.buckets[idx];
        let cur_gen = self.gen.load(Ordering::Relaxed) & 0x1F;

        let mut replace = 0;
        let mut worst = i32::MAX;
        for (i, e) in bucket.entries.iter().enumerate() {
            let d = e.data.load(Ordering::Relaxed);
            if d == 0 {
                replace = i;
                break;
            }
            let entry = Entry::unpack(d);
            if (e.key_xor.load(Ordering::Relaxed) ^ d) == key {
                // A qsearch store must not evict a deep main-search entry
                // for the same key.
                if qsearch_only && entry.depth > 1 {
                    return;
                }
                // Preserve a significantly deeper same-generation entry unless
                // the new bound is exact.
                if !qsearch_only
                    && entry.gen == cur_gen
                    && bound != BOUND_EXACT
                    && depth + 3 < entry.depth as i32
                {
                    return;
                }
                replace = i;
                break;
            }
            // Qsearch stores may only evict slots at depth <= 1; deeper
            // main-search entries are protected.
            if qsearch_only && entry.depth > 1 {
                continue;
            }
            let age_penalty = if entry.gen != cur_gen { 0 } else { 256 };
            let value = entry.depth as i32 * 8 + age_penalty;
            if value < worst {
                worst = value;
                replace = i;
            }
        }
        if qsearch_only {
            // No eligible slot (all deep): skip the store entirely.
            let eligible = bucket.entries.iter().any(|e| {
                let d = e.data.load(Ordering::Relaxed);
                d == 0
                    || (e.key_xor.load(Ordering::Relaxed) ^ d) == key
                    || Entry::unpack(d).depth <= 1
            });
            if !eligible {
                return;
            }
        }

        let mv_raw = mv.0;
        let score_c = score.clamp(-32000, 32000) as i16;
        let eval_c = eval.clamp(-32000, 32000) as i16;
        let depth_c = depth.clamp(-128, 127) as i8;
        let mut bound = bound;
        let mut new_d = Entry::pack(mv_raw, score_c, eval_c, depth_c, bound, tt_pv, cur_gen);
        if new_d == 0 {
            // Zero is the empty-slot sentinel in probe()/store_inner(); an
            // exact qsearch entry can legitimately pack to all-zero (depth 0,
            // score/eval 0, null move, gen 0). Re-encode it as a lower bound,
            // which is sound for an exact score, so it stays visible.
            bound = BOUND_LOWER;
            new_d = Entry::pack(mv_raw, score_c, eval_c, depth_c, bound, tt_pv, cur_gen);
        }
        let slot = &bucket.entries[replace];
        slot.data.store(new_d, Ordering::Relaxed);
        slot.key_xor.store(key ^ new_d, Ordering::Relaxed);
    }

    pub fn new_generation(&self) {
        let prev = self.gen.load(Ordering::Relaxed);
        self.gen.store((prev.wrapping_add(1)) & 0x1F, Ordering::Relaxed);
    }

    pub fn clear(&self) {
        for b in self.buckets.iter() {
            for e in b.entries.iter() {
                e.data.store(0, Ordering::Relaxed);
                e.key_xor.store(0, Ordering::Relaxed);
            }
        }
    }

    pub fn hashfull(&self) -> usize {
        let cur_gen = self.gen.load(Ordering::Relaxed) & 0x1F;
        let sample = 1000.min(self.buckets.len());
        let mut used = 0;
        for b in self.buckets.iter().take(sample) {
            for e in b.entries.iter() {
                let d = e.data.load(Ordering::Relaxed);
                if d != 0 && Entry::unpack(d).gen == cur_gen {
                    used += 1;
                }
            }
        }
        used * 1000 / (sample * 4)
    }
}
