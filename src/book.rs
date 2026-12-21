use crate::book_tables::POLYGLOT_RANDOM;
use crate::movegen::{generate, MoveList};
use crate::types::*;
use crate::board::{Position, NO_SQ, CASTLE_WK, CASTLE_WQ, CASTLE_BK, CASTLE_BQ};
use std::time::{SystemTime, UNIX_EPOCH};

pub const EMBEDDED_BOOK: &[u8] = include_bytes!("../books/catfish.bin");
const ENTRY_LEN: usize = 16;

fn piece_index(piece: u8) -> usize {
    let color = piece / 6;
    let ptype = (piece % 6) as usize;
    ptype * 2 + if color == WHITE { 1 } else { 0 }
}

/// Standard Polyglot Zobrist hash of a position, matching python-chess's
/// `chess.polyglot.zobrist_hash`.
pub fn polyglot_key(pos: &Position) -> u64 {
    let mut key = 0u64;
    for sq in 0..64 {
        let piece = pos.board[sq];
        if piece != EMPTY {
            key ^= POLYGLOT_RANDOM[64 * piece_index(piece) + sq];
        }
    }
    if pos.castling & CASTLE_WK != 0 {
        key ^= POLYGLOT_RANDOM[768];
    }
    if pos.castling & CASTLE_WQ != 0 {
        key ^= POLYGLOT_RANDOM[769];
    }
    if pos.castling & CASTLE_BK != 0 {
        key ^= POLYGLOT_RANDOM[770];
    }
    if pos.castling & CASTLE_BQ != 0 {
        key ^= POLYGLOT_RANDOM[771];
    }
    if pos.ep != NO_SQ {
        // Polyglot only hashes the en passant file when a pawn of the side to
        // move stands next to the pushed pawn and could capture it.
        let ep = pos.ep as i32;
        let (a, b) = if pos.side == WHITE {
            (ep - 9, ep - 7)
        } else {
            (ep + 7, ep + 9)
        };
        let own_pawns = pos.by_type[PAWN] & pos.by_color[pos.side as usize];
        let adjacent = |sq: i32| -> bool {
            sq >= 0 && sq < 64 && (own_pawns >> sq) & 1 != 0
        };
        if adjacent(a) || adjacent(b) {
            key ^= POLYGLOT_RANDOM[772 + file(pos.ep as Square) as usize];
        }
    }
    if pos.side == WHITE {
        key ^= POLYGLOT_RANDOM[780];
    }
    key
}

#[inline]
fn read_u16(bytes: &[u8], at: usize) -> u16 {
    u16::from_be_bytes([bytes[at], bytes[at + 1]])
}

#[inline]
fn read_u64(bytes: &[u8], at: usize) -> u64 {
    u64::from_be_bytes([
        bytes[at],
        bytes[at + 1],
        bytes[at + 2],
        bytes[at + 3],
        bytes[at + 4],
        bytes[at + 5],
        bytes[at + 6],
        bytes[at + 7],
    ])
}

/// Convert a Polyglot move word into a legal engine move for `pos`.
fn decode_legal(pos: &Position, word: u16) -> Option<Move> {
    let to_sq = make_sq((word & 7) as u8, ((word >> 3) & 7) as u8);
    let from_sq = make_sq(((word >> 6) & 7) as u8, ((word >> 9) & 7) as u8);
    let promo = (word >> 12) & 7;
    let promo_ptype = match promo {
        0 => None,
        1 => Some(KNIGHT),
        2 => Some(BISHOP),
        3 => Some(ROOK),
        4 => Some(QUEEN),
        _ => return None,
    };
    let mut list = MoveList::default();
    generate(pos, &mut list);
    for &mv in list.as_slice() {
        if mv.from() != from_sq || mv.to() != to_sq {
            continue;
        }
        if mv.is_promotion() != promo_ptype.is_some() {
            continue;
        }
        if let Some(pt) = promo_ptype {
            if mv.promo_ptype() != pt {
                continue;
            }
        }
        let mut after = pos.clone();
        after.make(mv);
        if !after.mover_in_check(pos.side) {
            return Some(mv);
        }
    }
    None
}

/// All legal book moves for `pos` with their weights.
pub fn candidates(pos: &Position, book: &[u8]) -> Vec<(Move, u32)> {
    let mut out: Vec<(Move, u32)> = Vec::new();
    if book.len() < ENTRY_LEN {
        return out;
    }
    let key = polyglot_key(pos);
    let n = book.len() / ENTRY_LEN;
    // Binary search for the first entry with key >= target.
    let (mut lo, mut hi) = (0usize, n);
    while lo < hi {
        let mid = (lo + hi) / 2;
        let k = read_u64(book, mid * ENTRY_LEN);
        if k < key {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    let mut i = lo;
    while i < n && read_u64(book, i * ENTRY_LEN) == key {
        let word = read_u16(book, i * ENTRY_LEN + 8);
        let weight = read_u16(book, i * ENTRY_LEN + 10) as u32;
        if weight > 0 {
            if let Some(mv) = decode_legal(pos, word) {
                if !out.iter().any(|(m, _)| *m == mv) {
                    out.push((mv, weight));
                }
            }
        }
        i += 1;
    }
    out
}

/// Pick a book move for `pos`, weighted by the book's weights.
pub fn probe_with_roll(pos: &Position, book: &[u8], roll: u64) -> Option<Move> {
    let candidates = candidates(pos, book);
    let mut total = 0u32;
    for &(_, w) in &candidates {
        total += w;
    }
    if candidates.is_empty() {
        return None;
    }
    let mut pick = (roll % total as u64) as u32;
    for (mv, w) in candidates {
        if pick < w {
            return Some(mv);
        }
        pick -= w;
    }
    None
}

pub fn probe(pos: &Position, book: &[u8]) -> Option<Move> {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    let roll = nanos ^ polyglot_key(pos).rotate_left(17);
    probe_with_roll(pos, book, roll)
}

/// Load an external Polyglot book file; falls back to the embedded book.
pub fn load(path: &str) -> Vec<u8> {
    if !path.is_empty() {
        if let Ok(data) = std::fs::read(path) {
            if data.len() >= ENTRY_LEN {
                return data;
            }
        }
    }
    EMBEDDED_BOOK.to_vec()
}

/// Pick a book move that fits positional play: among the moves with a weight
/// comparable to the most popular one, prefer development, castling and
/// central pawn moves, breaking ties with the same weighted roll as `probe`.
pub fn probe_positional(pos: &Position, book: &[u8], roll: u64) -> Option<Move> {
    use crate::personality::{move_prior, Mode};
    let candidates = candidates(pos, book);
    if candidates.is_empty() {
        return None;
    }
    let max_w = candidates.iter().map(|(_, w)| *w).max().unwrap_or(0);
    let mut pool: Vec<(Move, u32)> = candidates
        .into_iter()
        .filter(|(_, w)| *w * 2 >= max_w)
        .collect();
    let best_prior = pool
        .iter()
        .map(|(m, _)| move_prior(pos, *m, Mode::Positional))
        .max()
        .unwrap_or(0);
    pool.retain(|(m, _)| move_prior(pos, *m, Mode::Positional) == best_prior);
    let mut total = 0u32;
    for &(_, w) in &pool {
        total += w;
    }
    let mut pick = (roll % total as u64) as u32;
    for (mv, w) in pool {
        if pick < w {
            return Some(mv);
        }
        pick -= w;
    }
    None
}

/// Positional book pick with a time-based roll.
pub fn probe_positional_rand(pos: &Position, book: &[u8]) -> Option<Move> {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    let roll = nanos ^ polyglot_key(pos).rotate_left(17);
    probe_positional(pos, book, roll)
}
