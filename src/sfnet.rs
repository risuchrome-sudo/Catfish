// Catfish - port of Stockfish's NNUE evaluation.
//
// This file is derived from Stockfish (https://github.com/official-stockfish/Stockfish),
// Copyright (C) 2004-2026 The Stockfish developers, and is distributed under the
// GNU General Public License version 3. See LICENSE.
//! Port of Stockfish's NNUE evaluation (dev-20261130, net nn-cffaa7088d7d).
//!
//! Three feature sets feed one shared feature transformer, and 92 bucketed
//! "head" networks turn its output into a score:
//!
//!   K32H3       67584 inputs - piece on square, relative to the king
//!   FullThreats 59808 inputs - attacker/attacked piece relationships
//!   PP_3Wide     4560 inputs - unordered pawn pairs
//!
//! Verified against Stockfish's own `eval` command; see tools/check_sfnet.py.

use crate::bitboard::{pop_lsb, tables, FILE_A, FILE_H};
use crate::board::Position;
use crate::sfnet_tables::*;
use crate::types::*;
use std::sync::OnceLock;

static NET: OnceLock<SfNet> = OnceLock::new();

/// Load the Stockfish network once; later calls are no-ops.
pub fn load_file(path: &str) -> Result<(), String> {
    if NET.get().is_some() {
        return Ok(());
    }
    let net = SfNet::load(path)?;
    let _ = NET.set(net);
    Ok(())
}

pub fn net() -> Option<&'static SfNet> {
    NET.get()
}

pub const HDL: usize = 1024; // feature transformer output width (L1)

pub type Acc = [i16; HDL];
const L2: usize = 32;
const FC1_IN: usize = 2 * L2; // pair activations: squared + clipped
const FC2_IN: usize = 2 * L2 + 2 * L2;

/// Feature-set bases inside the flattened 131952-wide input vector.
const THREAT_BASE: usize = 0;
const PAIR_BASE: usize = 0;
const PSQ_BASE: usize = 0;

struct Head {
    fc0_b: [i32; L2],
    fc0_w: Box<[i8]>,
    fc1_b: [i32; L2],
    fc1_w: Box<[i8]>,
    fc2_b: i32,
    fc2_w: Box<[i8]>,
}

pub struct SfNet {
    ft_bias: Box<[i16]>,
    threat_w: Box<[i8]>,
    pair_w: Box<[i8]>,
    psq_w: Box<[i8]>,
    heads: Vec<Head>,
    stack_index: [u16; 192],
    #[cfg(target_arch = "x86_64")]
    avx2: bool,
}

#[inline(always)]
fn sf_pc(pc: u8) -> usize {
    if (pc as usize) < 6 {
        pc as usize + 1
    } else {
        pc as usize + 3
    }
}

#[inline(always)]
fn i16_at(data: &[u8], off: usize) -> i16 {
    i16::from_le_bytes([data[off], data[off + 1]])
}

#[inline(always)]
fn i32_at(data: &[u8], off: usize) -> i32 {
    i32::from_le_bytes([data[off], data[off + 1], data[off + 2], data[off + 3]])
}

fn i8_slice(data: &[u8], off: usize, len: usize) -> Box<[i8]> {
    data[off..off + len]
        .iter()
        .map(|&b| b as i8)
        .collect::<Vec<i8>>()
        .into_boxed_slice()
}

impl SfNet {
    pub fn load(path: &str) -> Result<SfNet, String> {
        let data = std::fs::read(path).map_err(|e| format!("read {path}: {e}"))?;
        let mut p = 0usize;

        let version = i32_at(&data, p);
        p += 4;
        let _hash = i32_at(&data, p);
        p += 4;
        if version != 0x6A42_4A3A && data.len() < 1000 {
            return Err("not an NNUE file".into());
        }
        let desc_len = i32_at(&data, p) as usize;
        p += 4 + desc_len;
        let _ls_hash = i32_at(&data, p);
        p += 4;
        let raw_stacks = i32_at(&data, p) as usize;
        p += 4;
        let stored = i32_at(&data, p) as usize;
        p += 4;
        let mut fallback = [0u16; 192];
        for i in 0..raw_stacks {
            fallback[i] = i16_at(&data, p) as u16;
            p += 2;
        }
        // Buckets that store their own head get consecutive ids; the rest alias
        // the bucket their fallback entry points at.
        let mut stack_index = [0u16; 192];
        let mut next = 0u16;
        for s in 0..raw_stacks {
            if fallback[s] as usize == s {
                stack_index[s] = next;
                next += 1;
            }
        }
        if next as usize != stored {
            return Err(format!("{next} stored heads, file says {stored}"));
        }
        for s in 0..raw_stacks {
            stack_index[s] = stack_index[fallback[s] as usize];
        }

        // Feature transformer: hash, biases, threats, pairs, king-relative psq.
        p += 4;
        let mut ft_bias = vec![0i16; HDL];
        for (i, slot) in ft_bias.iter_mut().enumerate() {
            *slot = i16_at(&data, p + i * 2);
        }
        p += HDL * 2;

        let threat_len = THREAT_DIMS as usize * HDL;
        let threat_w = i8_slice(&data, p, threat_len);
        p += threat_len;
        let pair_len = PP_DIMS2 as usize * HDL;
        let pair_w = i8_slice(&data, p, pair_len);
        p += pair_len;
        let psq_len = K32H3_DIMS as usize * HDL;
        let psq_w = i8_slice(&data, p, psq_len);
        p += psq_len;

        let mut heads = Vec::with_capacity(stored);
        for _ in 0..stored {
            p += 4; // per-head hash
            let mut h = Head {
                fc0_b: [0; L2],
                fc0_w: Box::new([]),
                fc1_b: [0; L2],
                fc1_w: Box::new([]),
                fc2_b: 0,
                fc2_w: Box::new([]),
            };
            for i in 0..L2 {
                h.fc0_b[i] = i32_at(&data, p + i * 4);
            }
            p += L2 * 4;
            h.fc0_w = i8_slice(&data, p, L2 * HDL);
            p += L2 * HDL;
            for i in 0..L2 {
                h.fc1_b[i] = i32_at(&data, p + i * 4);
            }
            p += L2 * 4;
            h.fc1_w = i8_slice(&data, p, L2 * FC1_IN);
            p += L2 * FC1_IN;
            h.fc2_b = i32_at(&data, p);
            p += 4;
            h.fc2_w = i8_slice(&data, p, FC2_IN);
            p += FC2_IN;
            heads.push(h);
        }

        if p != data.len() {
            return Err(format!("parsed {p} bytes, file has {}", data.len()));
        }

        Ok(SfNet {
            ft_bias: ft_bias.into_boxed_slice(),
            threat_w,
            pair_w,
            psq_w,
            heads,
            stack_index,
            #[cfg(target_arch = "x86_64")]
            avx2: is_x86_feature_detected!("avx2"),
        })
    }

    #[inline(always)]
    fn add_feature(acc: &mut Acc, w: &[i8], idx: usize) {
        let row = unsafe { w.get_unchecked(idx * HDL..idx * HDL + HDL) };
        for j in 0..HDL {
            unsafe {
                *acc.get_unchecked_mut(j) = acc.get_unchecked(j).wrapping_add(*row.get_unchecked(j) as i16);
            }
        }
    }

    fn pair_features(pos: &Position, persp: u8, ksq: Square, out: &mut impl Push) {
        let orient = ORIENT_TBL[ksq as usize] ^ (56 * persp);
        let pawns = pos.by_type[PAWN];
        let mut by_color = [0u64; 2];
        by_color[0] = pawns & pos.by_color[0];
        by_color[1] = pawns & pos.by_color[1];
        let mut a = pawns;
        while a != 0 {
            let from = pop_lsb(&mut a);
            let ac = if by_color[1] & (1u64 << from) != 0 { 1 } else { 0 };
            let mut partners = PAWN_PAIR_BB[from as usize] & pawns;
            while partners != 0 {
                let to = pop_lsb(&mut partners);
                if to < from {
                    continue; // each unordered pair once
                }
                let bc = if by_color[1] & (1u64 << to) != 0 { 1 } else { 0 };
                let a_id = (ac ^ persp) as u32 * 48 + (from ^ orient) as u32 - 8;
                let b_id = (bc ^ persp) as u32 * 48 + (to ^ orient) as u32 - 8;
                let (hi, lo) = if a_id > b_id { (a_id, b_id) } else { (b_id, a_id) };
                out.push(hi * (hi - 1) / 2 + lo + THREAT_DIMS);
            }
        }
    }

    fn threat_features(pos: &Position, persp: u8, ksq: Square, out: &mut impl Push) {
        let orient = ORIENT_TBL[ksq as usize] ^ (56 * persp);
        let swap = 8 * persp;
        let pawns = pos.by_type[PAWN];
        let pawn_targets = pos.by_type[KNIGHT] | pos.by_type[ROOK];
        let minor_targets =
            pawns | pos.by_type[KNIGHT] | pos.by_type[BISHOP] | pos.by_type[ROOK];
        let queen_targets = minor_targets | pos.by_type[QUEEN];
        let occ = pos.all;

        let mut push = |attacker: u8, from: Square, to: Square| {
            let attacked = pos.board[to as usize];
            if attacked == EMPTY {
                return;
            }
            let ao = sf_pc(attacker) ^ swap as usize;
            let dof = sf_pc(attacked) ^ swap as usize;
            let (fo, tob) = (from ^ orient, to ^ orient);
            let idx = THREAT_LUT1[ao][dof][(fo < tob) as usize]
                + THREAT_LUT2[(attacker % 6) as usize + 1][fo as usize][tob as usize] as u32;
            if (idx as usize) < THREAT_DIMS as usize {
                out.push(idx);
            }
        };

        // Pawn diagonal threats toward knights and rooks.
        let mut w = ((pos.by_color[WHITE as usize] & pawns & !FILE_H) << 9) & pawn_targets;
        while w != 0 {
            let to = pop_lsb(&mut w);
            push(PAWN as u8, to - 9, to);
        }
        let mut w = ((pos.by_color[WHITE as usize] & pawns & !FILE_A) << 7) & pawn_targets;
        while w != 0 {
            let to = pop_lsb(&mut w);
            push(PAWN as u8, to - 7, to);
        }
        let mut w = ((pos.by_color[BLACK as usize] & pawns & !FILE_A) >> 9) & pawn_targets;
        while w != 0 {
            let to = pop_lsb(&mut w);
            push((PAWN + 6) as u8, to + 9, to);
        }
        let mut w = ((pos.by_color[BLACK as usize] & pawns & !FILE_H) >> 7) & pawn_targets;
        while w != 0 {
            let to = pop_lsb(&mut w);
            push((PAWN + 6) as u8, to + 7, to);
        }

        // Knights, bishops, rooks and queens attack pawn...queen targets.
        for c in 0..2u8 {
            for pt in [KNIGHT, BISHOP, ROOK, QUEEN] {
                let targets = if pt == KNIGHT || pt == QUEEN { queen_targets } else { minor_targets };
                let mut bb = pos.by_type[pt] & pos.by_color[c as usize];
                let pc = piece_code(c, pt);
                while bb != 0 {
                    let from = pop_lsb(&mut bb);
                    let mut att = tables().attacks_from(pt, from, occ) & targets;
                    while att != 0 {
                        let to = pop_lsb(&mut att);
                        push(pc, from, to);
                    }
                }
            }
        }
    }

    /// King-relative piece-on-square features, plus the per-perspective king block.
    fn psq_features(pos: &Position, persp: u8, out: &mut impl Push) {
        let ksq = pos.king_sq[persp as usize];
        let flip = 56 * persp;
        let orient = ORIENT_TBL[ksq as usize] ^ flip;
        let kb = KING_BUCKETS[(ksq ^ flip) as usize] as u32;
        let opp = persp ^ 1;
        let block = if pos.by_type[QUEEN] & pos.by_color[opp as usize] != 0 {
            2
        } else if pos.by_type[ROOK] | pos.by_type[QUEEN] != 0 {
            1
        } else {
            0
        };
        let base = block * BLOCK_DIMS;
        let mut occ = pos.all;
        while occ != 0 {
            let sq = pop_lsb(&mut occ);
            let pc = pos.board[sq as usize];
            let ptype = (pc % 6) as u32;
            let is_friend = ((pc as usize) < 6) == (persp == WHITE);
            // Both kings share one slot: the king is always "us".
            let slot = if ptype == KING as u32 {
                10
            } else {
                2 * ptype + if is_friend { 0 } else { 1 }
            };
            out.push(base + ((sq as u32) ^ (slot * 64 + kb + orient as u32)));
        }
    }

    /// Full rebuild of one perspective's accumulator.
    fn accumulate(&self, pos: &Position, persp: u8, acc: &mut Acc, buf: &mut Vec<u32>) {
        for (j, slot) in acc.iter_mut().enumerate() {
            *slot = self.ft_bias[j];
        }

        let ksq = pos.king_sq[persp as usize];

        buf.clear();
        Self::psq_features(pos, persp, buf);
        for &i in buf.iter() {
            Self::add_feature(acc, &self.psq_w, i as usize + PSQ_BASE);
        }

        buf.clear();
        Self::threat_features(pos, persp, ksq, buf);
        for &i in buf.iter() {
            Self::add_feature(acc, &self.threat_w, i as usize + THREAT_BASE);
        }

        buf.clear();
        Self::pair_features(pos, persp, ksq, buf);
        for &i in buf.iter() {
            let idx = i as usize - THREAT_DIMS as usize;
            Self::add_feature(acc, &self.pair_w, idx + PAIR_BASE);
        }
    }

    /// Feature indices in Stockfish's order, for diffs against the C++ oracle.
    pub fn debug_features(&self, pos: &Position, persp: u8) -> (Vec<u32>, Vec<u32>, Vec<u32>) {
        let mut psq = Vec::new();
        let mut thr = Vec::new();
        let mut pp = Vec::new();
        Self::psq_features(pos, persp, &mut psq);
        Self::threat_features(pos, persp, pos.king_sq[persp as usize], &mut thr);
        Self::pair_features(pos, persp, pos.king_sq[persp as usize], &mut pp);
        (psq, thr, pp)
    }
}

pub trait Push {
    fn push(&mut self, v: u32);
}
impl Push for Vec<u32> {
    #[inline(always)]
    fn push(&mut self, v: u32) {
        Vec::push(self, v);
    }
}
pub struct Fixed<'a> {
    pub buf: &'a mut [u32],
    pub n: usize,
}
impl Push for Fixed<'_> {
    #[inline(always)]
    fn push(&mut self, v: u32) {
        self.buf[self.n] = v;
        self.n += 1;
    }
}

pub const MAX_PSQ: usize = 40;
pub const MAX_THR: usize = 192;
pub const MAX_PP: usize = 96;

/// One perspective's active features, sorted so two positions can be diffed.
#[derive(Clone, Copy)]
pub struct Feats {
    pub psq: [u32; MAX_PSQ],
    pub n_psq: usize,
    pub thr: [u32; MAX_THR],
    pub n_thr: usize,
    pub pp: [u32; MAX_PP],
    pub n_pp: usize,
}

impl Default for Feats {
    fn default() -> Self {
        Feats {
            psq: [0; MAX_PSQ],
            n_psq: 0,
            thr: [0; MAX_THR],
            n_thr: 0,
            pp: [0; MAX_PP],
            n_pp: 0,
        }
    }
}

impl SfNet {
    #[inline(always)]
    fn add_signed(acc: &mut [i16], w: &[i8], idx: usize, sign: i16) {
        #[cfg(target_arch = "x86_64")]
        {
            if is_x86_feature_detected!("avx2") {
                // SAFETY: AVX2 was detected just above.
                unsafe { add_row_avx2(acc, w, idx, sign) };
                return;
            }
        }
        let row = unsafe { w.get_unchecked(idx * HDL..idx * HDL + HDL) };
        for j in 0..HDL {
            unsafe {
                *acc.get_unchecked_mut(j) =
                    acc.get_unchecked(j).wrapping_add(sign.wrapping_mul(*row.get_unchecked(j) as i16));
            }
        }
    }

    /// Walk two sorted index lists, applying removals then additions in place.
    fn apply_diff(acc: &mut [i16], prev: &[u32], cur: &[u32], w: &[i8], base: usize) {
        let (mut i, mut j) = (0usize, 0usize);
        while i < prev.len() || j < cur.len() {
            let take_prev = j >= cur.len() || (i < prev.len() && prev[i] < cur[j]);
            if take_prev {
                Self::add_signed(acc, w, prev[i] as usize + base, -1);
                i += 1;
            } else if i >= prev.len() || cur[j] < prev[i] {
                Self::add_signed(acc, w, cur[j] as usize + base, 1);
                j += 1;
            } else {
                i += 1;
                j += 1;
            }
        }
    }

    /// Sorted feature lists for one perspective, written into `f`.
    pub fn feats_into(&self, pos: &Position, persp: u8, f: &mut Feats) {
        let ksq = pos.king_sq[persp as usize];
        {
            let mut w = Fixed { buf: &mut f.psq, n: 0 };
            Self::psq_features(pos, persp, &mut w);
            f.n_psq = w.n;
        }
        {
            let mut w = Fixed { buf: &mut f.thr, n: 0 };
            Self::threat_features(pos, persp, ksq, &mut w);
            f.n_thr = w.n;
        }
        {
            let mut w = Fixed { buf: &mut f.pp, n: 0 };
            Self::pair_features(pos, persp, ksq, &mut w);
            f.n_pp = w.n;
        }
        f.psq[..f.n_psq].sort_unstable();
        f.thr[..f.n_thr].sort_unstable();
        f.pp[..f.n_pp].sort_unstable();
    }

    /// Sorted feature lists for one perspective.
    pub fn feats(&self, pos: &Position, persp: u8) -> Feats {
        let mut f = Feats::default();
        self.feats_into(pos, persp, &mut f);
        f
    }

    /// Full rebuild of one perspective's accumulator.
    pub fn refresh_acc(&self, pos: &Position, persp: u8, acc: &mut [i16]) {
        let f = self.feats(pos, persp);
        for (j, slot) in acc.iter_mut().enumerate() {
            *slot = self.ft_bias[j];
        }
        for k in 0..f.n_psq {
            Self::add_signed(acc, &self.psq_w, f.psq[k] as usize, 1);
        }
        for k in 0..f.n_thr {
            Self::add_signed(acc, &self.threat_w, f.thr[k] as usize, 1);
        }
        for k in 0..f.n_pp {
            let idx = f.pp[k] as usize - THREAT_DIMS as usize;
            Self::add_signed(acc, &self.pair_w, idx, 1);
        }
    }

    /// Carry a parent accumulator to a child by applying only the changed features.
    pub fn update_acc(&self, prev: &Feats, cur: &Feats, prev_acc: &[i16], acc: &mut [i16]) {
        acc.copy_from_slice(prev_acc);
        Self::apply_diff(acc, &prev.psq[..prev.n_psq], &cur.psq[..cur.n_psq], &self.psq_w, 0);
        Self::apply_diff(acc, &prev.thr[..prev.n_thr], &cur.thr[..cur.n_thr], &self.threat_w, 0);
        let pm = &prev.pp[..prev.n_pp];
        let cm = &cur.pp[..cur.n_pp];
        let base = THREAT_DIMS as usize;
        let (mut i, mut j) = (0usize, 0usize);
        while i < pm.len() || j < cm.len() {
            let take_prev = j >= cm.len() || (i < pm.len() && pm[i] < cm[j]);
            if take_prev {
                Self::add_signed(acc, &self.pair_w, pm[i] as usize - base, -1);
                i += 1;
            } else if i >= pm.len() || cm[j] < pm[i] {
                Self::add_signed(acc, &self.pair_w, cm[j] as usize - base, 1);
                j += 1;
            } else {
                i += 1;
                j += 1;
            }
        }
    }

    /// Score one position from two ready accumulators, in Stockfish internal units.
    pub fn forward(&self, pos: &Position, acc: [&[i16]; 2]) -> i32 {
        self.head(pos, acc).4
    }

    #[inline]
    fn head(&self, pos: &Position, acc: [&[i16]; 2]) -> ([i32; L2], [i32; L2], i32, i32, i32) {
        #[cfg(target_arch = "x86_64")]
        {
            // SAFETY: reachable only when the CPU reported AVX2 at load time.
            if self.avx2 {
                return unsafe { self.head_avx2(pos, acc) };
            }
        }
        let mut input = [0u8; HDL];
        transform_scalar(&mut input, acc);
        let head = &self.heads[self.layer_stack(pos)];
        let fc0 = fc0_scalar(head, &input);
        head_tail(head, fc0)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn head_avx2(
        &self,
        pos: &Position,
        acc: [&[i16]; 2],
    ) -> ([i32; L2], [i32; L2], i32, i32, i32) {
        let mut input = [0u8; HDL];
        transform_avx2(&mut input, acc);
        let head = &self.heads[self.layer_stack(pos)];
        let fc0 = fc0_avx2(head, &input);
        head_tail(head, fc0)
    }

    fn layer_stack(&self, pos: &Position) -> usize {
        let stm = pos.side as usize;
        let pieces = pos.all.count_ones() as usize;
        let band = (pieces - 1) / 4;
        let queens = 2 * usize::from(pos.by_type[QUEEN] & pos.by_color[stm] != 0)
            + usize::from(pos.by_type[QUEEN] & pos.by_color[stm ^ 1] != 0);
        let pawns = pos.by_type[PAWN];
        let queenside = FILE_A | (FILE_A << 1) | (FILE_A << 2) | (FILE_A << 3);
        let layout = if pawns == 0 {
            2
        } else if pawns & queenside != 0 && pawns & !queenside != 0 {
            0
        } else {
            1
        };
        let officers = |c: usize| {
            (pos.by_color[c] & !(pos.by_type[PAWN] | pos.by_type[KING])).count_ones()
        };
        let many = u32::from(officers(0).max(officers(1)) >= 2);
        self.stack_index[((band * 4 + queens) * 3 + layout) * 2 + many as usize] as usize
    }

    /// Transformed feature vector and chosen head, for stage-by-stage diffs.
    pub fn debug_transform(&self, pos: &Position) -> (usize, Vec<u8>) {
        let mut acc = [[0i16; HDL]; 2];
        let mut buf = Vec::with_capacity(256);
        let perspectives = [pos.side, pos.side ^ 1];
        for (slot, &persp) in perspectives.iter().enumerate() {
            self.accumulate(pos, persp, &mut acc[slot], &mut buf);
        }
        let mut input = [0u8; HDL];
        for persp in 0..2usize {
            let off = persp * (HDL / 2);
            let a = &acc[persp];
            for j in 0..HDL / 2 {
                let x = a[j].clamp(0, 255) as u32;
                let y = a[j + HDL / 2].clamp(0, 255) as u32;
                input[off + j] = ((x * y) >> 9) as u8;
            }
        }
        (self.layer_stack(pos), input.to_vec())
    }

    /// Raw net evaluation in internal units, from the side to move's view.
    pub fn eval(&self, pos: &Position) -> i32 {
        self.run(pos).4
    }

    /// Head intermediates, for stage-by-stage diffs against Stockfish.
    pub fn debug_head(&self, pos: &Position) -> ([i32; L2], [i32; L2], i32, i32) {
        let (fc0, fc1, fc2, skip, _) = self.run(pos);
        (fc0, fc1, fc2, skip)
    }

    fn run(&self, pos: &Position) -> ([i32; L2], [i32; L2], i32, i32, i32) {
        // Stockfish's output halves are [side to move, opponent], not [white, black].
        let mut acc = [[0i16; HDL]; 2];
        let mut buf = Vec::with_capacity(256);
        let perspectives = [pos.side, pos.side ^ 1];
        for (slot, &persp) in perspectives.iter().enumerate() {
            self.accumulate(pos, persp, &mut acc[slot], &mut buf);
        }
        self.head(pos, [&acc[0], &acc[1]])
    }

    /// Stockfish's post-net material and 50-move scaling.
    pub fn scale(&self, v: i32, pos: &Position) -> i32 {
        const PV: [i64; 6] = [208, 781, 825, 1276, 2538, 0];
        let mut material = 521 * pos.by_type[PAWN].count_ones() as i64;
        for pt in KNIGHT..QUEEN + 1 {
            material += pos.by_type[pt].count_ones() as i64 * PV[pt];
        }
        let mut x = v as i64;
        x += material * x / 90649;
        x -= x * pos.halfmove as i64 / 189;
        x.clamp(-19000, 19000) as i32
    }
}

// ---------------------------------------------------------------------------
// Head kernels: plain Rust, plus an AVX2 path taken when the CPU has it.
// ---------------------------------------------------------------------------

#[inline]
fn transform_scalar(input: &mut [u8; HDL], acc: [&[i16]; 2]) {
    for persp in 0..2usize {
        let off = persp * (HDL / 2);
        let a = acc[persp];
        for j in 0..HDL / 2 {
            let x = a[j].clamp(0, 255) as u32;
            let y = a[j + HDL / 2].clamp(0, 255) as u32;
            input[off + j] = ((x * y) >> 9) as u8;
        }
    }
}

#[inline]
fn fc0_scalar(head: &Head, input: &[u8; HDL]) -> [i32; L2] {
    let mut fc0 = [0i32; L2];
    // Eight partial sums per row so the compiler can use packed multiply-add.
    for o in 0..L2 {
        let row = &head.fc0_w[o * HDL..(o + 1) * HDL];
        let mut part = [0i32; 8];
        for j in (0..HDL).step_by(8) {
            for (k, slot) in part.iter_mut().enumerate() {
                *slot += row[j + k] as i32 * input[j + k] as i32;
            }
        }
        fc0[o] = head.fc0_b[o] + part.iter().sum::<i32>();
    }
    fc0
}

#[inline]
fn head_tail(head: &Head, fc0: [i32; L2]) -> ([i32; L2], [i32; L2], i32, i32, i32) {
    let mut cat = [0u8; FC1_IN];
    for o in 0..L2 {
        cat[o] = (((fc0[o] as i64 * fc0[o] as i64) >> 21).min(127)) as u8;
        cat[L2 + o] = (fc0[o].max(0) >> 7).min(127) as u8;
    }

    let mut fc1 = [0i32; L2];
    for o in 0..L2 {
        let row = &head.fc1_w[o * FC1_IN..(o + 1) * FC1_IN];
        let mut s = head.fc1_b[o];
        for j in 0..FC1_IN {
            s += row[j] as i32 * cat[j] as i32;
        }
        fc1[o] = s;
    }

    let mut cat2 = [0u8; FC2_IN];
    cat2[..FC1_IN].copy_from_slice(&cat);
    for o in 0..L2 {
        cat2[FC1_IN + o] = (((fc1[o] as i64 * fc1[o] as i64) >> 19).min(127)) as u8;
        cat2[FC1_IN + L2 + o] = (fc1[o].max(0) >> 6).min(127) as u8;
    }

    let mut s = head.fc2_b;
    for j in 0..FC2_IN {
        s += head.fc2_w[j] as i32 * cat2[j] as i32;
    }
    let skip = fc0[L2 - 2] - fc0[L2 - 1];
    let positional = ((s + skip) as i64 * 9600 / 16384) as i32;
    (fc0, fc1, s, skip, positional / 16)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn transform_avx2(input: &mut [u8; HDL], acc: [&[i16]; 2]) {
    use std::arch::x86_64::*;
    let zero = _mm256_setzero_si256();
    let cap = _mm256_set1_epi16(255);
    for persp in 0..2usize {
        let a = acc[persp];
        let lo = a.as_ptr();
        let hi = a.as_ptr().add(HDL / 2);
        let dst = input.as_mut_ptr().add(persp * (HDL / 2));
        let mut j = 0usize;
        while j < HDL / 2 {
            let l = _mm256_loadu_si256(lo.add(j) as *const __m256i);
            let h = _mm256_loadu_si256(hi.add(j) as *const __m256i);
            let l = _mm256_min_epi16(_mm256_max_epi16(l, zero), cap);
            let h = _mm256_min_epi16(_mm256_max_epi16(h, zero), cap);
            // Each factor is at most 255, so the product fits and >>9 gives 0..=127.
            let p = _mm256_srli_epi16(_mm256_mullo_epi16(l, h), 9);
            let packed = _mm256_packus_epi16(p, p);
            let bytes = _mm_unpacklo_epi64(
                _mm256_castsi256_si128(packed),
                _mm256_extracti128_si256(packed, 1),
            );
            _mm_storeu_si128(dst.add(j) as *mut __m128i, bytes);
            j += 16;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn fc0_avx2(head: &Head, input: &[u8; HDL]) -> [i32; L2] {
    use std::arch::x86_64::*;
    // Inputs are at most 127 and weights at most 127, so the pairwise
    // multiply-add never saturates its 16-bit intermediate.
    let ones = _mm256_set1_epi16(1);
    let mut fc0 = [0i32; L2];
    let xp = input.as_ptr();
    for o in 0..L2 {
        let row = head.fc0_w.as_ptr().add(o * HDL);
        let mut a0 = _mm256_setzero_si256();
        let mut a1 = _mm256_setzero_si256();
        let mut j = 0usize;
        while j < HDL {
            let x0 = _mm256_loadu_si256(xp.add(j) as *const __m256i);
            let w0 = _mm256_loadu_si256(row.add(j) as *const __m256i);
            let x1 = _mm256_loadu_si256(xp.add(j + 32) as *const __m256i);
            let w1 = _mm256_loadu_si256(row.add(j + 32) as *const __m256i);
            a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_maddubs_epi16(x0, w0), ones));
            a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(_mm256_maddubs_epi16(x1, w1), ones));
            j += 64;
        }
        let total = _mm256_add_epi32(a0, a1);
        let mut t = [0i32; 8];
        _mm256_storeu_si256(t.as_mut_ptr() as *mut __m256i, total);
        fc0[o] = head.fc0_b[o] + t.iter().sum::<i32>();
    }
    fc0
}

/// `acc[i] += sign * weight_row[i]` over one 1024-wide feature row.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn add_row_avx2(acc: &mut [i16], w: &[i8], idx: usize, sign: i16) {
    use std::arch::x86_64::*;
    let row = w.as_ptr().add(idx * HDL);
    let ap = acc.as_mut_ptr();
    let mut j = 0usize;
    while j < HDL {
        let wb = _mm256_loadu_si256(row.add(j) as *const __m256i);
        let wl = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(wb));
        let wh = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(wb, 1));
        let al = _mm256_loadu_si256(ap.add(j) as *const __m256i);
        let ah = _mm256_loadu_si256(ap.add(j + 16) as *const __m256i);
        // 16-bit wraparound matches the scalar `wrapping_add` lane for lane.
        let (nl, nh) = if sign > 0 {
            (_mm256_add_epi16(al, wl), _mm256_add_epi16(ah, wh))
        } else {
            (_mm256_sub_epi16(al, wl), _mm256_sub_epi16(ah, wh))
        };
        _mm256_storeu_si256(ap.add(j) as *mut __m256i, nl);
        _mm256_storeu_si256(ap.add(j + 16) as *mut __m256i, nh);
        j += 32;
    }
}
