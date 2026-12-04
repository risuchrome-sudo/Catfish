use crate::bitboard::*;
use crate::board::*;
use crate::types::*;

pub const SEE_VALUE: [i32; 6] = [100, 320, 330, 500, 950, 20000];

/// All pieces of either colour attacking `sq` given occupancy `occ`.
pub fn attackers_to(pos: &Position, sq: Square, occ: u64) -> u64 {
    let t = tables();
    let mut att = 0u64;
    let bishops = pos.by_type[BISHOP] | pos.by_type[QUEEN];
    let rooks = pos.by_type[ROOK] | pos.by_type[QUEEN];
    att |= t.pawn[WHITE as usize][sq as usize] & pos.by_type[PAWN] & pos.by_color[BLACK as usize];
    att |= t.pawn[BLACK as usize][sq as usize] & pos.by_type[PAWN] & pos.by_color[WHITE as usize];
    att |= t.knight[sq as usize] & pos.by_type[KNIGHT];
    att |= t.king[sq as usize] & pos.by_type[KING];
    att |= t.bishop_attacks(sq, occ) & bishops;
    att |= t.rook_attacks(sq, occ) & rooks;
    att
}

/// Least valuable attacker of `color` in the set `attackers`.
fn least_valuable(attackers: u64, color: u8, pos: &Position) -> Option<(usize, Square)> {
    let own = attackers & pos.by_color[color as usize];
    if own == 0 {
        return None;
    }
    for ptype in [PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING] {
        let bb = own & pos.by_type[ptype];
        if bb != 0 {
            return Some((ptype, lsb(bb)));
        }
    }
    None
}

/// Static exchange evaluation: material balance of the capture sequence on `mv.to()`.
pub fn see(pos: &Position, mv: Move) -> i32 {
    if !mv.is_capture() && !mv.is_promotion() {
        return 0;
    }
    let to = mv.to();
    let from = mv.from();
    let mut gain = [0i32; 32];
    let mut d = 0usize;

    let victim = if mv.kind() == EN_PASSANT {
        PAWN
    } else {
        let p = pos.board[to as usize];
        if p == EMPTY {
            return 0;
        }
        (p % 6) as usize
    };
    gain[0] = SEE_VALUE[victim];
    if mv.is_promotion() {
        gain[0] += SEE_VALUE[mv.promo_ptype()] - SEE_VALUE[PAWN];
    }

    let mut occ = pos.all ^ bb_of(from);
    if mv.kind() == EN_PASSANT {
        let cap_sq = if pos.side == WHITE { to - 8 } else { to + 8 };
        occ ^= bb_of(cap_sq);
    }
    let mut side = pos.side ^ 1;
    let mut piece_on_target = pos.board[from as usize] as usize % 6;
    if mv.is_promotion() {
        piece_on_target = mv.promo_ptype();
    }
    let mut attackers = attackers_to(pos, to, occ) & occ;

    while d < 30 {
        let found = least_valuable(attackers, side, pos);
        let (ptype, sq) = match found {
            Some(x) => x,
            None => break,
        };
        d += 1;
        gain[d] = SEE_VALUE[piece_on_target] - gain[d - 1];
        if gain[d - 1].max(-gain[d]) < 0 {
            // Both sides would stop gaining; the earlier bound stands.
            break;
        }
        occ ^= bb_of(sq);
        attackers = attackers_to(pos, to, occ) & occ;
        piece_on_target = ptype;
        side ^= 1;
    }

    while d > 0 {
        gain[d - 1] = -gain[d - 1].max(-gain[d]);
        d -= 1;
    }
    gain[0]
}
