//! Learned evaluation (small NNUE-style network).
//!
//! Layout: 32 king buckets x 768 inputs (12 piece types x 64 squares, mirrored
//! for the perspective's side) -> 256 clipped-ReLU -> 16 clipped-ReLU -> 1, all
//! integer at inference time. Both perspectives feed the output layer, the side
//! to move's half first, so the network sees the opponent's king position too.
//! The bucket comes from each perspective's own king (file x rank pair), so a
//! piece is worth different things depending on where that king stands. The
//! first layer is folded into an incrementally updated accumulator per
//! perspective; a king move rebuilds that perspective's accumulator.

use crate::types::*;
use std::sync::OnceLock;

pub const HIDDEN: usize = 256;
pub const N_OUT: usize = 16;
pub const PERSP: usize = 2;
pub const BUCKETS: usize = 32;
pub const N_IN: usize = BUCKETS * 768;

/// King's bucket: exact file, rank pair, a1 first (own side of the board).
#[inline(always)]
pub fn bucket_of(sq: usize) -> usize {
    (sq & 7) + 8 * ((sq >> 3) / 2)
}

/// Square of `persp`'s king, 0 if the board holds no king of that colour.
#[inline(always)]
fn king_sq(persp: usize, board: &[u8; 64]) -> usize {
    let want = if persp == WHITE as usize {
        KING as u8
    } else {
        (KING + 6) as u8
    };
    board.iter().position(|&p| p == want).unwrap_or(0)
}

/// King bucket for `persp`, taken from its own king on `board`.
#[inline(always)]
pub fn bucket(persp: usize, board: &[u8; 64]) -> usize {
    let k = king_sq(persp, board);
    let k = if persp == WHITE as usize { k } else { k ^ 56 };
    bucket_of(k)
}

/// Feature index for `piece` (0..11, white PNBRQK then black) on `sq`, seen
/// from `persp`'s side of the board, in king `bucket`.
#[inline(always)]
pub fn feature(persp: usize, piece: usize, sq: usize, bucket: usize) -> usize {
    let base = if persp == WHITE as usize {
        piece * 64 + sq
    } else {
        let mirrored = if piece < 6 { piece + 6 } else { piece - 6 };
        mirrored * 64 + (sq ^ 56)
    };
    bucket * 768 + base
}

pub struct Nnue {
    /// [BUCKETS * 768 * HIDDEN], feature-major.
    pub w1: Vec<i16>,
    pub b1: Vec<i32>,
    /// [N_OUT * 2 * HIDDEN], side-to-move half first.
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
        if version != 3 || hidden != HIDDEN || n_out != N_OUT {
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
        let w1 = i16s(BUCKETS * 768 * HIDDEN, &mut off, &bytes)?;
        let b1 = i32s(HIDDEN, &mut off, &bytes)?;
        let w2 = i16s(N_OUT * 2 * HIDDEN, &mut off, &bytes)?;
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
    fn apply(&self, acc: &mut [i32], persp: usize, piece: usize, sq: usize, sign: i32, bucket: usize) {
        let base = feature(persp, piece, sq, bucket) * HIDDEN;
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
        let bkt = bucket(persp, board);
        for sq in 0..64 {
            let p = board[sq];
            if p != EMPTY {
                self.apply(acc, persp, p as usize, sq, 1, bkt);
            }
        }
    }

    /// Move one accumulator one ply deeper, applying the board change.
    /// `prev` and `out` are full two-perspective blocks (2 * HIDDEN).
    #[inline]
    pub fn push(&self, prev: &[i32], out: &mut [i32], before: &[u8; 64], after: &[u8; 64]) {
        out.copy_from_slice(prev);
        // A king move changes every feature of that perspective, so rebuild.
        let king_moved = (0..64).any(|sq| {
            let (a, b) = (before[sq], after[sq]);
            a != b && (a == KING as u8 || a == (KING + 6) as u8 || b == KING as u8 || b == (KING + 6) as u8)
        });
        if king_moved {
            for persp in 0..2 {
                self.refresh(&mut out[persp * HIDDEN..(persp + 1) * HIDDEN], persp, after);
            }
            return;
        }
        let b0 = bucket(0, after);
        let b1 = bucket(1, after);
        for sq in 0..64 {
            let a = before[sq];
            let b = after[sq];
            if a == b {
                continue;
            }
            if a != EMPTY {
                let p = a as usize;
                self.apply(&mut out[0..HIDDEN], 0, p, sq, -1, b0);
                self.apply(&mut out[HIDDEN..], 1, p, sq, -1, b1);
            }
            if b != EMPTY {
                let p = b as usize;
                self.apply(&mut out[0..HIDDEN], 0, p, sq, 1, b0);
                self.apply(&mut out[HIDDEN..], 1, p, sq, 1, b1);
            }
        }
    }

    /// Evaluate from the side to move's point of view. `acc` holds both
    /// perspectives (2 * HIDDEN ints), `stm` selects which one leads.
    pub fn eval(&self, acc: &[i32], stm: usize) -> i32 {
        // Activations stay in 0..255 so the second layer can run as packed
        // 16-bit multiply-adds instead of 32-bit multiplies.
        let mut a1 = [0i16; 2 * HIDDEN];
        for p in 0..2 {
            let src = &acc[p * HIDDEN..(p + 1) * HIDDEN];
            let dst = if p == stm { 0 } else { HIDDEN };
            for h in 0..HIDDEN {
                a1[dst + h] = (((src[h] * 255) >> 10).clamp(0, 255)) as i16;
            }
        }
        let mut y2 = [0i32; N_OUT];
        for k in 0..N_OUT {
            let mut s = self.b2[k];
            let col = &self.w2[k * 2 * HIDDEN..(k + 1) * 2 * HIDDEN];
            for i in 0..2 * HIDDEN {
                s += (col[i] as i32) * (a1[i] as i32);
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

/// Load an explicit net file (UCI `NnueFile`). Must run before the first
/// evaluation, which is where the default lookup happens.
pub fn load_file(path: &str) -> Result<(), String> {
    if NET.get().is_some() {
        return Ok(());
    }
    let net = Nnue::load(path).ok_or_else(|| format!("failed to load NNUE net {path}"))?;
    let _ = NET.set(Some(net));
    Ok(())
}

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
