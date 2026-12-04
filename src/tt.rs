use crate::types::Move;
use std::sync::atomic::{AtomicU64, AtomicU8, Ordering};

pub const TT_EXACT: u8 = 0;
pub const TT_LOWER: u8 = 1;
pub const TT_UPPER: u8 = 2;

/// A transposition table entry is shared between search threads, so it is stored
/// as two atomically written words. Races between threads are benign for an
/// engine: a torn read can only cost a little search accuracy, never correctness.
#[derive(Clone, Copy)]
pub struct TTData {
    pub mv: Move,
    pub score: i32,
    pub depth: i32,
    pub flag: u8,
}

#[inline(always)]
fn pack(mv: Move, score: i32, depth: i32, flag: u8, age: u8) -> u64 {
    let mv = (mv.0 as u64) & 0xFFFF;
    let score = (score.clamp(-30000, 30000) as i16 as u16) as u64;
    let depth = depth.clamp(0, 255) as u64;
    mv | (score << 16) | (depth << 32) | ((flag as u64 & 0xFF) << 40) | ((age as u64) << 48)
}

#[inline(always)]
fn packed_mv(d: u64) -> Move {
    Move((d & 0xFFFF) as u16)
}

#[inline(always)]
fn packed_score(d: u64) -> i32 {
    ((d >> 16) as u16 as i16) as i32
}

#[inline(always)]
fn packed_depth(d: u64) -> i32 {
    ((d >> 32) & 0xFF) as i32
}

#[inline(always)]
fn packed_flag(d: u64) -> u8 {
    ((d >> 40) & 0xFF) as u8
}

#[inline(always)]
fn packed_age(d: u64) -> u8 {
    ((d >> 48) & 0xFF) as u8
}

pub struct TT {
    keys: Box<[AtomicU64]>,
    data: Box<[AtomicU64]>,
    mask: usize,
    generation: AtomicU8,
}

impl TT {
    pub fn new(mb: usize) -> TT {
        let bytes = mb.max(1) * 1024 * 1024;
        let count = ((bytes / 16).next_power_of_two() / 2).max(1024);
        let keys: Vec<AtomicU64> = (0..count).map(|_| AtomicU64::new(0)).collect();
        let data: Vec<AtomicU64> = (0..count).map(|_| AtomicU64::new(0)).collect();
        TT {
            keys: keys.into_boxed_slice(),
            data: data.into_boxed_slice(),
            mask: count - 1,
            generation: AtomicU8::new(0),
        }
    }

    pub fn clear(&self) {
        for w in self.keys.iter() {
            w.store(0, Ordering::Relaxed);
        }
        for w in self.data.iter() {
            w.store(0, Ordering::Relaxed);
        }
        self.generation.store(0, Ordering::Relaxed);
    }

    pub fn new_search(&self) -> u8 {
        self.generation.fetch_add(1, Ordering::Relaxed).wrapping_add(1)
    }

    pub fn generation(&self) -> u8 {
        self.generation.load(Ordering::Relaxed)
    }

    #[inline(always)]
    fn idx(&self, key: u64) -> usize {
        (key as usize) & self.mask
    }

    pub fn probe(&self, key: u64) -> Option<TTData> {
        let i = self.idx(key);
        let stored = self.keys[i].load(Ordering::Acquire);
        if stored != key {
            return None;
        }
        let d = self.data[i].load(Ordering::Relaxed);
        let depth = packed_depth(d);
        if depth > 0 {
            Some(TTData {
                mv: packed_mv(d),
                score: packed_score(d),
                depth,
                flag: packed_flag(d),
            })
        } else {
            None
        }
    }

    pub fn probe_move(&self, key: u64) -> Option<Move> {
        let i = self.idx(key);
        if self.keys[i].load(Ordering::Relaxed) == key {
            let mv = packed_mv(self.data[i].load(Ordering::Relaxed));
            if mv != Move::NULL {
                return Some(mv);
            }
        }
        None
    }

    pub fn store(&self, key: u64, mv: Move, score: i32, depth: i32, flag: u8) {
        let i = self.idx(key);
        let generation = self.generation.load(Ordering::Relaxed);
        let old_key = self.keys[i].load(Ordering::Relaxed);
        let old = self.data[i].load(Ordering::Relaxed);
        let same = old_key == key;
        let replace = !same || packed_age(old) != generation || depth > packed_depth(old);
        if !replace {
            return;
        }
        let keep_mv = if mv == Move::NULL && same { packed_mv(old) } else { mv };
        // Data first, then the key with release ordering: a reader that sees the
        // new key with an acquire load also sees the matching data.
        self.data[i].store(pack(keep_mv, score, depth, flag, generation), Ordering::Relaxed);
        self.keys[i].store(key, Ordering::Release);
    }

    /// Approximate fill rate in permille, for the `info hashfull` field.
    pub fn hashfull(&self) -> u32 {
        let count = 1000.min(self.data.len());
        let generation = self.generation.load(Ordering::Relaxed);
        let mut used = 0usize;
        for w in self.data[..count].iter() {
            let d = w.load(Ordering::Relaxed);
            if packed_age(d) == generation && packed_depth(d) > 0 {
                used += 1;
            }
        }
        (used * 1000 / count) as u32
    }
}
