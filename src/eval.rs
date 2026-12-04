use crate::bitboard::*;
use crate::board::*;
use crate::types::*;
use std::sync::OnceLock;

pub const MG_VALUE: [i32; 6] = [100, 320, 330, 500, 950, 0];
pub const EG_VALUE: [i32; 6] = [120, 310, 320, 550, 1000, 0];
pub const PHASE: [i32; 6] = [0, 1, 1, 2, 4, 0];
pub const TOTAL_PHASE: i32 = 24;

const fn flip(rows: [[i32; 8]; 8]) -> [i32; 64] {
    let mut out = [0i32; 64];
    let mut r = 0;
    while r < 8 {
        let mut f = 0;
        while f < 8 {
            out[(7 - r) * 8 + f] = rows[r][f];
            f += 1;
        }
        r += 1;
    }
    out
}

const PAWN_MG: [i32; 64] = flip([
    [0, 0, 0, 0, 0, 0, 0, 0],
    [50, 50, 50, 50, 50, 50, 50, 50],
    [10, 10, 20, 30, 30, 20, 10, 10],
    [5, 5, 10, 25, 25, 10, 5, 5],
    [0, 0, 0, 20, 20, 0, 0, 0],
    [5, -5, -10, 0, 0, -10, -5, 5],
    [5, 10, 10, -20, -20, 10, 10, 5],
    [0, 0, 0, 0, 0, 0, 0, 0],
]);

const PAWN_EG: [i32; 64] = flip([
    [0, 0, 0, 0, 0, 0, 0, 0],
    [80, 80, 80, 80, 80, 80, 80, 80],
    [50, 50, 50, 50, 50, 50, 50, 50],
    [30, 30, 30, 30, 30, 30, 30, 30],
    [15, 15, 15, 15, 15, 15, 15, 15],
    [5, 5, 5, 5, 5, 5, 5, 5],
    [0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0],
]);

const KNIGHT_MG: [i32; 64] = flip([
    [-50, -40, -30, -30, -30, -30, -40, -50],
    [-40, -20, 0, 0, 0, 0, -20, -40],
    [-30, 0, 10, 15, 15, 10, 0, -30],
    [-30, 5, 15, 20, 20, 15, 5, -30],
    [-30, 0, 15, 20, 20, 15, 0, -30],
    [-30, 5, 10, 15, 15, 10, 5, -30],
    [-40, -20, 0, 5, 5, 0, -20, -40],
    [-50, -40, -30, -30, -30, -30, -40, -50],
]);

const BISHOP_MG: [i32; 64] = flip([
    [-20, -10, -10, -10, -10, -10, -10, -20],
    [-10, 0, 0, 0, 0, 0, 0, -10],
    [-10, 0, 5, 10, 10, 5, 0, -10],
    [-10, 5, 5, 10, 10, 5, 5, -10],
    [-10, 0, 10, 10, 10, 10, 0, -10],
    [-10, 10, 10, 10, 10, 10, 10, -10],
    [-10, 5, 0, 0, 0, 0, 5, -10],
    [-20, -10, -10, -10, -10, -10, -10, -20],
]);

const ROOK_MG: [i32; 64] = flip([
    [0, 0, 0, 0, 0, 0, 0, 0],
    [5, 10, 10, 10, 10, 10, 10, 5],
    [-5, 0, 0, 0, 0, 0, 0, -5],
    [-5, 0, 0, 0, 0, 0, 0, -5],
    [-5, 0, 0, 0, 0, 0, 0, -5],
    [-5, 0, 0, 0, 0, 0, 0, -5],
    [-5, 0, 0, 0, 0, 0, 0, -5],
    [0, 0, 0, 5, 5, 0, 0, 0],
]);

const QUEEN_MG: [i32; 64] = flip([
    [-20, -10, -10, -5, -5, -10, -10, -20],
    [-10, 0, 0, 0, 0, 0, 0, -10],
    [-10, 0, 5, 5, 5, 5, 0, -10],
    [-5, 0, 5, 5, 5, 5, 0, -5],
    [0, 0, 5, 5, 5, 5, 0, -5],
    [-10, 5, 5, 5, 5, 5, 0, -10],
    [-10, 0, 5, 0, 0, 0, 0, -10],
    [-20, -10, -10, -5, -5, -10, -10, -20],
]);

const KING_MG: [i32; 64] = flip([
    [-30, -40, -40, -50, -50, -40, -40, -30],
    [-30, -40, -40, -50, -50, -40, -40, -30],
    [-30, -40, -40, -50, -50, -40, -40, -30],
    [-30, -40, -40, -50, -50, -40, -40, -30],
    [-20, -30, -30, -40, -40, -30, -30, -20],
    [-10, -20, -20, -20, -20, -20, -20, -10],
    [20, 20, 0, 0, 0, 0, 20, 20],
    [20, 30, 10, 0, 0, 10, 30, 20],
]);

const KING_EG: [i32; 64] = flip([
    [-50, -40, -30, -20, -20, -30, -40, -50],
    [-30, -20, -10, 0, 0, -10, -20, -30],
    [-30, -10, 20, 30, 30, 20, -10, -30],
    [-30, -10, 30, 40, 40, 30, -10, -30],
    [-30, -10, 30, 40, 40, 30, -10, -30],
    [-30, -10, 20, 30, 30, 20, -10, -30],
    [-30, -30, 0, 0, 0, 0, -30, -30],
    [-50, -30, -30, -30, -30, -30, -30, -50],
]);

const PASSED_BONUS: [i32; 8] = [0, 10, 15, 25, 40, 60, 90, 0];
const PASSED_BONUS_EG: [i32; 8] = [0, 15, 25, 45, 75, 120, 180, 0];

const MOBILITY_MG: [i32; 6] = [0, 4, 4, 3, 1, 0];
const MOBILITY_EG: [i32; 6] = [0, 4, 5, 4, 2, 0];

pub struct EvalTables {
    /// Squares in front of a pawn (same and adjacent files), for passed-pawn tests.
    pub front_span: [[u64; 64]; 2],
    pub pawn_attacks_span: [[u64; 64]; 2],
    pub king_zone: [u64; 64],
    pub passed: [[u64; 64]; 2],
}

fn eval_tables() -> &'static EvalTables {
    static E: OnceLock<EvalTables> = OnceLock::new();
    E.get_or_init(|| {
        let mut front_span = [[0u64; 64]; 2];
        let mut pawn_attacks_span = [[0u64; 64]; 2];
        let mut king_zone = [0u64; 64];
        let mut passed = [[0u64; 64]; 2];
        for sq in 0..64u8 {
            let f = file(sq) as i32;
            let r = rank(sq) as i32;
            for (color, dr) in [(WHITE, 1i32), (BLACK, -1i32)] {
                let mut span = 0u64;
                let mut rr = r + dr;
                while (0..8).contains(&rr) {
                    for df in -1..=1 {
                        let ff = f + df;
                        if (0..8).contains(&ff) {
                            span |= bb_of(make_sq(ff as u8, rr as u8));
                        }
                    }
                    rr += dr;
                }
                front_span[color as usize][sq as usize] = span;
                let mut atk = 0u64;
                let rr = r + dr;
                if (0..8).contains(&rr) {
                    for df in -1..=1 {
                        let ff = f + df;
                        if (0..8).contains(&ff) {
                            atk |= bb_of(make_sq(ff as u8, rr as u8));
                        }
                    }
                }
                pawn_attacks_span[color as usize][sq as usize] = atk;
                passed[color as usize][sq as usize] = span;
            }
            let mut zone = 0u64;
            for df in -1..=1 {
                for dr in -1..=1 {
                    let ff = f + df;
                    let rr = r + dr;
                    if (0..8).contains(&ff) && (0..8).contains(&rr) {
                        zone |= bb_of(make_sq(ff as u8, rr as u8));
                    }
                }
            }
            zone |= bb_of(sq);
            king_zone[sq as usize] = zone;
        }
        EvalTables {
            front_span,
            pawn_attacks_span,
            king_zone,
            passed,
        }
    })
}

#[inline(always)]
fn psqt(ptype: usize, color: u8, sq: Square) -> (i32, i32) {
    let s = if color == WHITE { sq } else { mirror_sq(sq) } as usize;
    match ptype {
        PAWN => (PAWN_MG[s], PAWN_EG[s]),
        KNIGHT => (KNIGHT_MG[s], KNIGHT_MG[s]),
        BISHOP => (BISHOP_MG[s], BISHOP_MG[s]),
        ROOK => (ROOK_MG[s], ROOK_MG[s]),
        QUEEN => (QUEEN_MG[s], QUEEN_MG[s]),
        KING => (KING_MG[s], KING_EG[s]),
        _ => (0, 0),
    }
}

/// Static evaluation in centipawns, from the side-to-move's point of view.
pub fn evaluate(pos: &Position) -> i32 {
    let t = tables();
    let e = eval_tables();
    let mut mg: i32 = 0;
    let mut eg: i32 = 0;
    let mut phase: i32 = 0;

    let mut both_pawns = [0u64; 2];
    let mut pawns_by_file = [[0u32; 8]; 2];
    both_pawns[WHITE as usize] = pos.by_type[PAWN] & pos.by_color[WHITE as usize];
    both_pawns[BLACK as usize] = pos.by_type[PAWN] & pos.by_color[BLACK as usize];
    for color in 0..2usize {
        for sq in 0..64u8 {
            if both_pawns[color] & bb_of(sq) != 0 {
                pawns_by_file[color][file(sq) as usize] += 1;
            }
        }
    }

    for color in 0..2u8 {
        let us = color as usize;
        let own = pos.by_color[us];
        let enemy = pos.by_color[us ^ 1];
        let occ = pos.all;

        for ptype in 0..6 {
            let mut bb = pos.by_type[ptype] & own;
            while bb != 0 {
                let sq = pop_lsb(&mut bb);
                let sign = if color == WHITE { 1 } else { -1 };
                let (pm, pe) = psqt(ptype, color, sq);
                mg += sign * (MG_VALUE[ptype] + pm);
                eg += sign * (EG_VALUE[ptype] + pe);
                phase += PHASE[ptype];

                // Mobility.
                if ptype != PAWN && ptype != KING {
                    let att = t.attacks_from(ptype, sq, occ) & !own;
                    let mob = popcount(att) as i32;
                    mg += sign * mob * MOBILITY_MG[ptype];
                    eg += sign * mob * MOBILITY_EG[ptype];
                }
            }
        }

        // Passed pawns. `both_pawns` is filled for both colours up front.
        let mut bb = pos.by_type[PAWN] & own;
        while bb != 0 {
            let sq = pop_lsb(&mut bb);
            let front = e.passed[us][sq as usize];
            if front & both_pawns[us ^ 1] == 0 {
                let r = if color == WHITE { rank(sq) } else { 7 - rank(sq) } as usize;
                mg += if color == WHITE {
                    PASSED_BONUS[r]
                } else {
                    -PASSED_BONUS[r]
                };
                eg += if color == WHITE {
                    PASSED_BONUS_EG[r]
                } else {
                    -PASSED_BONUS_EG[r]
                };
            }
        }

        // Rooks on open / semi-open files.
        let own_pawns = pos.by_type[PAWN] & own;
        let enemy_pawns = pos.by_type[PAWN] & enemy;
        let mut rooks = pos.by_type[ROOK] & own;
        while rooks != 0 {
            let sq = pop_lsb(&mut rooks);
            let fbb = file_bb(file(sq));
            if own_pawns & fbb == 0 {
                let v = if enemy_pawns & fbb == 0 { 25 } else { 12 };
                if color == WHITE {
                    mg += v;
                    eg += v / 2;
                } else {
                    mg -= v;
                    eg -= v / 2;
                }
            }
        }

        // Bishop pair.
        if popcount(pos.by_type[BISHOP] & own) >= 2 {
            if color == WHITE {
                mg += 30;
                eg += 50;
            } else {
                mg -= 30;
                eg -= 50;
            }
        }

        // Doubled and isolated pawns.
        let ksign = if color == WHITE { 1 } else { -1 };
        for f in 0..8 {
            let n = pawns_by_file[us][f];
            if n > 1 {
                let v = 12 * (n as i32 - 1);
                mg -= ksign * v;
                eg -= ksign * v;
            }
            if n > 0 {
                let left = if f > 0 { pawns_by_file[us][f - 1] } else { 0 };
                let right = if f < 7 { pawns_by_file[us][f + 1] } else { 0 };
                if left == 0 && right == 0 {
                    let v = 14;
                    mg -= ksign * v;
                    eg -= ksign * v;
                }
            }
        }

        // King safety (midgame only): pawn shield and attackers near the king.
        let ksq = pos.king_sq[us];
        let mut shield = 0i32;
        let f0 = file(ksq) as i32;
        let r0 = rank(ksq) as i32;
        let shield_rank = r0 + if color == WHITE { 1 } else { -1 };
        if (0..8).contains(&shield_rank) {
            for df in -1..=1 {
                let ff = f0 + df;
                if (0..8).contains(&ff) {
                    if bb_of(make_sq(ff as u8, shield_rank as u8)) & own_pawns != 0 {
                        shield += 1;
                    }
                }
            }
        }
        let ks = if color == WHITE { 1 } else { -1 };
        mg += ks * (shield * 8 - if shield == 0 { 20 } else { 0 });

        // Enemy attackers in our king zone.
        let zone = e.king_zone[ksq as usize];
        let mut attackers = 0i32;
        for ptype in [KNIGHT, BISHOP, ROOK, QUEEN] {
            let mut bb = pos.by_type[ptype] & enemy;
            while bb != 0 {
                let sq = pop_lsb(&mut bb);
                if t.attacks_from(ptype, sq, occ) & zone != 0 {
                    attackers += 1;
                }
            }
        }
        let danger = attackers * attackers * 3;
        mg -= ks * danger;
    }

    // Bishop on same colour as its own pawns is mildly bad; skip for speed.
    let tempo = 10;
    let sign = if pos.side == WHITE { 1 } else { -1 };
    let score = (mg * phase + eg * (TOTAL_PHASE - phase)) / TOTAL_PHASE;
    score * sign + tempo
}
