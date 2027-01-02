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
pub const EVAL_NONE: i16 = i16::MIN;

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
    gen: AtomicU8,
}

impl TT {
    pub fn new(mb: usize) -> TT {
        let bytes = mb.max(1).saturating_mul(1024 * 1024);
        let count = (bytes / std::mem::size_of::<Bucket>()).max(1);
        let mut buckets = Vec::with_capacity(count);
        buckets.resize_with(count, Bucket::default);
        TT {
            buckets,
            gen: AtomicU8::new(0),
        }
    }

    /// Number of 64-byte buckets allocated (exact MB sizing via Lemire fast-range).
    #[inline]
    pub fn bucket_count(&self) -> usize {
        self.buckets.len()
    }

    /// Returns `(buckets_ptr, bucket_count)` for lock-free direct probing without
    /// chasing `Arc<TT>` on every node. Callers must keep the owning `Arc<TT>` alive.
    #[inline(always)]
    pub fn raw_table(&self) -> (*const Bucket, usize) {
        (self.buckets.as_ptr(), self.buckets.len())
    }

    /// Lemire's 128-bit multiply-high fast-range map: exact uniform index into
    /// `[0, len)` in a single `umulh`/`mul` instruction with no division and no
    /// power-of-two memory rounding.
    #[inline(always)]
    fn index_raw(len: usize, key: u64) -> usize {
        (((key as u128) * (len as u128)) >> 64) as usize
    }

    /// Lemire's 128-bit multiply-high fast-range map: exact uniform index into
    /// `[0, buckets.len())` in a single `umulh`/`mul` instruction with no division
    /// and no power-of-two memory rounding.
    #[inline(always)]
    fn index(&self, key: u64) -> usize {
        Self::index_raw(self.buckets.len(), key)
    }

    /// # Safety
    /// `(ptr, len)` must come from `TT::raw_table` of a live `TT`.
    #[inline(always)]
    pub unsafe fn prefetch_raw(ptr: *const Bucket, len: usize, key: u64) {
        let p = ptr.add(Self::index_raw(len, key)) as *const u8;
        #[cfg(target_arch = "aarch64")]
        std::arch::asm!("prfm pldl1keep, [{p}]", p = in(reg) p, options(nostack, readonly, preserves_flags));
        #[cfg(target_arch = "x86_64")]
        std::arch::x86_64::_mm_prefetch(p as *const i8, std::arch::x86_64::_MM_HINT_T0);
        let _ = p;
    }

    #[inline]
    pub fn prefetch(&self, key: u64) {
        unsafe { Self::prefetch_raw(self.buckets.as_ptr(), self.buckets.len(), key) }
    }

    /// # Safety
    /// `(ptr, len)` must come from `TT::raw_table` of a live `TT`.
    #[inline(always)]
    pub unsafe fn probe_raw(ptr: *const Bucket, len: usize, key: u64) -> Option<Entry> {
        let bucket = &*ptr.add(Self::index_raw(len, key));
        // Load all 4 `(key_xor, data)` pairs via 4 `ldp` instructions on ARM64
        // (each 64-bit aligned half is single-copy atomic under FEAT_LSE2), and
        // select with branchless `csel` matching slot priority `0 > 1 > 2 > 3`.
        #[cfg(target_arch = "aarch64")]
        let (k0, d0, k1, d1, k2, d2, k3, d3) = {
            let p = bucket.entries.as_ptr() as *const u64;
            let (k0, d0, k1, d1, k2, d2, k3, d3): (u64, u64, u64, u64, u64, u64, u64, u64);
            std::arch::asm!(
                "ldp {k0}, {d0}, [{p}]",
                "ldp {k1}, {d1}, [{p}, #16]",
                "ldp {k2}, {d2}, [{p}, #32]",
                "ldp {k3}, {d3}, [{p}, #48]",
                p = in(reg) p,
                k0 = out(reg) k0, d0 = out(reg) d0,
                k1 = out(reg) k1, d1 = out(reg) d1,
                k2 = out(reg) k2, d2 = out(reg) d2,
                k3 = out(reg) k3, d3 = out(reg) d3,
                options(nostack, readonly, preserves_flags),
            );
            (k0, d0, k1, d1, k2, d2, k3, d3)
        };
        #[cfg(not(target_arch = "aarch64"))]
        let (k0, d0, k1, d1, k2, d2, k3, d3) = (
            bucket.entries[0].key_xor.load(Ordering::Relaxed),
            bucket.entries[0].data.load(Ordering::Relaxed),
            bucket.entries[1].key_xor.load(Ordering::Relaxed),
            bucket.entries[1].data.load(Ordering::Relaxed),
            bucket.entries[2].key_xor.load(Ordering::Relaxed),
            bucket.entries[2].data.load(Ordering::Relaxed),
            bucket.entries[3].key_xor.load(Ordering::Relaxed),
            bucket.entries[3].data.load(Ordering::Relaxed),
        );

        let mut hit = if d3 != 0 && (k3 ^ d3) == key { d3 } else { 0 };
        if d2 != 0 && (k2 ^ d2) == key {
            hit = d2;
        }
        if d1 != 0 && (k1 ^ d1) == key {
            hit = d1;
        }
        if d0 != 0 && (k0 ^ d0) == key {
            hit = d0;
        }
        if hit != 0 {
            Some(Entry::unpack(hit))
        } else {
            None
        }
    }

    #[inline]
    pub fn probe(&self, key: u64) -> Option<Entry> {
        unsafe { Self::probe_raw(self.buckets.as_ptr(), self.buckets.len(), key) }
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
        // SAFETY: Lemire multiply-high guarantees `idx < self.buckets.len()`.
        let bucket = unsafe { self.buckets.get_unchecked(idx) };
        let cur_gen = self.gen.load(Ordering::Relaxed) & 0x1F;

        let mut replace = 0;
        let mut worst = i32::MAX;
        let mut found = false;
        let mut same_key = false;
        let mut old_entry = Entry::default();

        for (i, e) in bucket.entries.iter().enumerate() {
            let k = e.key_xor.load(Ordering::Relaxed);
            let d = e.data.load(Ordering::Relaxed);
            if d == 0 {
                replace = i;
                found = true;
                break;
            }
            let e_depth = (d >> 48) as u8 as i8;
            if (k ^ d) == key {
                // A qsearch store must not evict a deep main-search entry
                // for the same key.
                if qsearch_only && e_depth > 1 {
                    return;
                }
                // Preserve a significantly deeper same-generation entry unless
                // the new bound is exact.
                if !qsearch_only
                    && bound != BOUND_EXACT
                    && depth + 3 + 2 * (tt_pv as i32) < e_depth as i32
                {
                    return;
                }
                replace = i;
                found = true;
                same_key = true;
                old_entry = Entry::unpack(d);
                break;
            }
            // Qsearch stores may only evict slots at depth <= 1; deeper
            // main-search entries are protected.
            if qsearch_only && e_depth > 1 {
                continue;
            }
            // Stockfish-style relative-age replacement: evict shallowest / oldest.
            let e_gen = (d >> 59) as u8;
            let age_diff = cur_gen.wrapping_sub(e_gen) & 0x1F;
            let value = e_depth as i32 - 8 * (age_diff as i32);
            if value < worst {
                worst = value;
                replace = i;
                found = true;
            }
        }
        if !found {
            return;
        }

        // Preserve an existing best move when overwriting the same key with
        // Move::NULL or a fail-low (BOUND_UPPER) over a proven LOWER/EXACT move,
        // and preserve tt_pv history on the same key.
        let mv_raw = if same_key
            && old_entry.mv != 0
            && (mv == Move::NULL || (bound == BOUND_UPPER && old_entry.bound != BOUND_UPPER))
        {
            old_entry.mv
        } else {
            mv.0
        };
        let tt_pv = tt_pv || (same_key && old_entry.tt_pv);
        let score_c = score.clamp(-32000, 32000) as i16;
        let eval_c = if eval == EVAL_NONE as i32 {
            EVAL_NONE
        } else {
            eval.clamp(-32000, 32000) as i16
        };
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
        self.clear_with_threads(1);
    }

    /// Clear the table using up to `threads` workers for large tables (>= 64 MB).
    pub fn clear_with_threads(&self, threads: usize) {
        let n = self.buckets.len();
        let workers = threads.clamp(1, 64);
        if workers <= 1 || n < 1_048_576 {
            for b in self.buckets.iter() {
                for e in b.entries.iter() {
                    e.data.store(0, Ordering::Relaxed);
                    e.key_xor.store(0, Ordering::Relaxed);
                }
            }
            return;
        }
        let chunk = (n + workers - 1) / workers;
        std::thread::scope(|s| {
            for slice in self.buckets.chunks(chunk) {
                s.spawn(move || {
                    for b in slice.iter() {
                        for e in b.entries.iter() {
                            e.data.store(0, Ordering::Relaxed);
                            e.key_xor.store(0, Ordering::Relaxed);
                        }
                    }
                });
            }
        });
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preserves_move_and_tt_pv_on_upper_or_null_overwrite() {
        let tt = TT::new(1);
        let key = 0x1234_5678_9ABC_DEF0u64;
        let m1 = Move::new(12, 28); // e2e4
        let m2 = Move::new(11, 27); // d2d4
        tt.store(key, m1, 50, 40, 8, BOUND_LOWER, true);
        // Same-key fail-low at equal depth with different move: keep m1 and tt_pv!
        tt.store(key, m2, 30, 40, 8, BOUND_UPPER, false);
        let e = tt.probe(key).expect("entry present");
        assert_eq!(e.get_move(), m1);
        assert!(e.tt_pv);
        // Same-key exact overwrite with Move::NULL: still preserve m1!
        tt.store(key, Move::NULL, 35, 40, 9, BOUND_EXACT, false);
        let e2 = tt.probe(key).expect("entry present");
        assert_eq!(e2.get_move(), m1);
        assert!(e2.tt_pv);
        assert_eq!(e2.bound, BOUND_EXACT);
    }

    #[test]
    fn qsearch_never_evicts_deep_entries() {
        let tt = TT::new(1);
        // Keys 1..=5 all map to bucket 0 under Lemire fast-range (`(k * 16384) >> 64 == 0`).
        for k in 1..=4u64 {
            assert_eq!(tt.index(k), 0);
            tt.store(k, Move::new(1, 18), 10, 10, 6, BOUND_EXACT, false);
        }
        // Try a qsearch store into the same full bucket
        let qk = 5u64;
        assert_eq!(tt.index(qk), 0);
        tt.store_qsearch(qk, Move::new(2, 19), 5, 5, BOUND_LOWER);
        assert!(tt.probe(qk).is_none());
        for k in 1..=4u64 {
            assert!(tt.probe(k).is_some());
        }
    }

    #[test]
    fn exact_non_pow2_mb_sizing_and_clear() {
        let tt = TT::new(3);
        assert_eq!(tt.bucket_count(), 3 * 1024 * 1024 / std::mem::size_of::<Bucket>());
        let k = 0xDEAD_BEEF_CAFE_BABEu64;
        tt.store(k, Move::new(12, 28), 42, 35, 7, BOUND_EXACT, true);
        assert_eq!(tt.probe(k).unwrap().score, 42);
        tt.clear_with_threads(2);
        assert!(tt.probe(k).is_none());
    }
}
