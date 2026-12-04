//! Learned evaluation (small NNUE-style network).
//!
//! Layout: 768 inputs (12 piece types x 64 squares, mirrored for the side to
//! move) -> 128 clipped-ReLU -> 16 clipped-ReLU -> 1, all integer at inference
//! time. The first layer is folded into an incrementally updated accumulator,
//! one per perspective, so evaluating a node costs only the last two layers.

use crate::types::*;
use std::sync::OnceLock;

pub const HIDDEN: usize = 128;
pub const N_OUT: usize = 16;
pub const PERSP: usize = 2;

/// Feature index for `piece` (0..11, white PNBRQK then black) on `sq`, seen
/// from `persp`'s side of the board.
#[inline(always)]
pub fn feature(persp: usize, piece: usize, sq: usize) -> usize {
    if persp == WHITE as usize {
        piece * 64 + sq
    } else {
        let mirrored = if piece < 6 { piece + 6 } else { piece - 6 };
        mirrored * 64 + (sq ^ 56)
    }
}

pub struct Nnue {
    /// [768 * HIDDEN], feature-major.
    pub w1: Vec<i16>,
    pub b1: Vec<i32>,
    /// [HIDDEN * N_OUT], hidden-major.
    pub w2: Vec<i16>,
    pub b2: Vec<i32>,
    pub w3: Vec<i16>,
    pub b3: i32,
    pub out_div: i32,
}

impl Nnue {
    pub fn load(path: &str) -> Option<Nnue> {
        let bytes = std::fs::read(path).ok()?;
        if bytes.len() < 20 || &bytes[0..4] != b"CFNN" {
            return None;
        }
        let rd = |o: usize| u32::from_le_bytes(bytes[o..o + 4].try_into().unwrap()) as usize;
        let version = rd(4);
        let hidden = rd(8);
        let n_out = rd(12);
        let out_div = rd(16) as i32;
        if version != 1 || hidden != HIDDEN || n_out != N_OUT {
            return None;
        }
        let mut off = 20;
        let i16s = |n: usize, off: &mut usize, bytes: &[u8]| -> Option<Vec<i16>> {
            let end = *off + n * 2;
            if end > bytes.len() {
                return None;
            }
            let v = bytes[*off..end]
                .chunks_exact(2)
                .map(|c| i16::from_le_bytes([c[0], c[1]]))
                .collect();
            *off = end;
            Some(v)
        };
        let i32s = |n: usize, off: &mut usize, bytes: &[u8]| -> Option<Vec<i32>> {
            let end = *off + n * 4;
            if end > bytes.len() {
                return None;
            }
            let v = bytes[*off..end]
                .chunks_exact(4)
                .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            *off = end;
            Some(v)
        };
        let w1 = i16s(768 * HIDDEN, &mut off, &bytes)?;
        let b1 = i32s(HIDDEN, &mut off, &bytes)?;
        let w2 = i16s(HIDDEN * N_OUT, &mut off, &bytes)?;
        let b2 = i32s(N_OUT, &mut off, &bytes)?;
        let w3 = i16s(N_OUT, &mut off, &bytes)?;
        let b3 = i32s(1, &mut off, &bytes)?[0];
        Some(Nnue {
            w1,
            b1,
            w2,
            b2,
            w3,
            b3,
            out_div: if out_div == 0 { 653 } else { out_div },
        })
    }

    /// Add (sign = +1) or remove (sign = -1) one piece's weight column.
    #[inline]
    fn apply(&self, acc: &mut [i32], persp: usize, piece: usize, sq: usize, sign: i32) {
        let base = feature(persp, piece, sq) * HIDDEN;
        let col = &self.w1[base..base + HIDDEN];
        for (a, w) in acc.iter_mut().zip(col) {
            *a += sign * (*w as i32);
        }
    }

    /// Fully rebuild the accumulator for `persp` from the board.
    pub fn refresh(&self, acc: &mut [i32], persp: usize, board: &[u8; 64]) {
        for h in 0..HIDDEN {
            acc[h] = self.b1[h];
        }
        for sq in 0..64 {
            let p = board[sq];
            if p != EMPTY {
                self.apply(acc, persp, p as usize, sq, 1);
            }
        }
    }

    /// Move one accumulator one ply deeper, applying the board change.
    /// `prev` and `out` are full two-perspective blocks (2 * HIDDEN).
    #[inline]
    pub fn push(&self, prev: &[i32], out: &mut [i32], before: &[u8; 64], after: &[u8; 64]) {
        out.copy_from_slice(prev);
        for sq in 0..64 {
            let a = before[sq];
            let b = after[sq];
            if a == b {
                continue;
            }
            if a != EMPTY {
                let p = a as usize;
                self.apply(&mut out[0..HIDDEN], 0, p, sq, -1);
                self.apply(&mut out[HIDDEN..], 1, p, sq, -1);
            }
            if b != EMPTY {
                let p = b as usize;
                self.apply(&mut out[0..HIDDEN], 0, p, sq, 1);
                self.apply(&mut out[HIDDEN..], 1, p, sq, 1);
            }
        }
    }

    /// Evaluate from the side to move's accumulator (HIDDEN ints).
    pub fn eval(&self, acc: &[i32]) -> i32 {
        // Activations stay in 0..255 so the second layer can run as packed
        // 16-bit multiply-adds instead of 32-bit multiplies.
        let mut a1 = [0i16; HIDDEN];
        for h in 0..HIDDEN {
            a1[h] = (((acc[h] * 255) >> 10).clamp(0, 255)) as i16;
        }
        let mut y2 = [0i32; N_OUT];
        for k in 0..N_OUT {
            let mut s = self.b2[k];
            let col = &self.w2[k * HIDDEN..k * HIDDEN + HIDDEN];
            for h in 0..HIDDEN {
                s += (col[h] as i32) * (a1[h] as i32);
            }
            y2[k] = (s >> 10).clamp(0, 255);
        }
        let mut raw = self.b3;
        for k in 0..N_OUT {
            raw += self.w3[k] as i32 * y2[k];
        }
        raw / self.out_div
    }
}

static NET: OnceLock<Option<Nnue>> = OnceLock::new();

/// Load the network once. Missing or malformed file leaves the hand-written
/// evaluation in charge.
pub fn net() -> Option<&'static Nnue> {
    NET.get_or_init(|| {
        for p in [
            "catfish.nnue".to_string(),
            concat!(env!("CARGO_MANIFEST_DIR"), "/nets/catfish.nnue").to_string(),
        ] {
            if let Some(n) = Nnue::load(&p) {
                return Some(n);
            }
        }
        None
    })
    .as_ref()
}
