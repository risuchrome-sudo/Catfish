use crate::bitboard::*;
use crate::board::*;
use crate::types::*;

pub struct MoveList {
    pub moves: [Move; 256],
    pub len: usize,
}

impl Default for MoveList {
    fn default() -> Self {
        MoveList {
            moves: [Move::NULL; 256],
            len: 0,
        }
    }
}

impl MoveList {
    #[inline(always)]
    pub fn push(&mut self, mv: Move) {
        self.moves[self.len] = mv;
        self.len += 1;
    }

    #[inline(always)]
    pub fn as_slice(&self) -> &[Move] {
        &self.moves[..self.len]
    }

    #[inline(always)]
    pub fn clear(&mut self) {
        self.len = 0;
    }

    pub fn contains(&self, mv: Move) -> bool {
        self.as_slice().contains(&mv)
    }
}

/// Generate all pseudo-legal moves for the side to move.
pub fn generate(pos: &Position, list: &mut MoveList) {
    list.clear();
    let t = tables();
    let us = pos.side;
    let them = us ^ 1;
    let occ = pos.all;
    let own = pos.by_color[us as usize];
    let enemy = pos.by_color[them as usize];
    let empty = !occ;

    let pawns = pos.by_type[PAWN] & own;
    let promo_rank = if us == WHITE { RANK_8 } else { RANK_1 };
    let start_rank = if us == WHITE { RANK_2 } else { RANK_7 };

    let mut bb = pawns;
    while bb != 0 {
        let from = pop_lsb(&mut bb);
        let to: i32 = from as i32 + if us == WHITE { 8 } else { -8 };
        if to >= 0 && to < 64 {
            let to_sq = to as Square;
            if bb_of(to_sq) & empty != 0 {
                if bb_of(to_sq) & promo_rank != 0 {
                    for k in [PROMO_N, PROMO_B, PROMO_R, PROMO_Q] {
                        list.push(Move::new(from, to_sq, k));
                    }
                } else {
                    list.push(Move::new(from, to_sq, QUIET));
                    if bb_of(from) & start_rank != 0 {
                        let to2: i32 = to + if us == WHITE { 8 } else { -8 };
                        if to2 >= 0 && to2 < 64 && bb_of(to2 as Square) & empty != 0 {
                            list.push(Move::new(from, to2 as Square, DOUBLE_PUSH));
                        }
                    }
                }
            }
        }
        let mut caps = t.pawn[us as usize][from as usize] & enemy;
        while caps != 0 {
            let to = pop_lsb(&mut caps);
            if bb_of(to) & promo_rank != 0 {
                for k in [PCAP_N, PCAP_B, PCAP_R, PCAP_Q] {
                    list.push(Move::new(from, to, k));
                }
            } else {
                list.push(Move::new(from, to, CAPTURE));
            }
        }
        if pos.ep != NO_SQ
            && t.pawn[us as usize][from as usize] & bb_of(pos.ep) != 0
            && bb_of(pos.ep) & empty != 0
        {
            let cap_sq = if us == WHITE { pos.ep - 8 } else { pos.ep + 8 };
            if pos.board[cap_sq as usize] == piece_code(them, PAWN) {
                list.push(Move::new(from, pos.ep, EN_PASSANT));
            }
        }
    }

    let mut knights = pos.by_type[KNIGHT] & own;
    while knights != 0 {
        let from = pop_lsb(&mut knights);
        let mut targets = t.knight[from as usize] & !own;
        while targets != 0 {
            let to = pop_lsb(&mut targets);
            list.push(Move::new(
                from,
                to,
                if bb_of(to) & enemy != 0 { CAPTURE } else { QUIET },
            ));
        }
    }

    for (ptype, sliders) in [
        (BISHOP, pos.by_type[BISHOP] & own),
        (ROOK, pos.by_type[ROOK] & own),
        (QUEEN, pos.by_type[QUEEN] & own),
    ] {
        let mut bb = sliders;
        while bb != 0 {
            let from = pop_lsb(&mut bb);
            let mut targets = t.attacks_from(ptype, from, occ) & !own;
            while targets != 0 {
                let to = pop_lsb(&mut targets);
                list.push(Move::new(
                    from,
                    to,
                    if bb_of(to) & enemy != 0 { CAPTURE } else { QUIET },
                ));
            }
        }
    }

    let ksq = pos.king_sq[us as usize];
    let mut targets = t.king[ksq as usize] & !own;
    while targets != 0 {
        let to = pop_lsb(&mut targets);
        list.push(Move::new(
            ksq,
            to,
            if bb_of(to) & enemy != 0 { CAPTURE } else { QUIET },
        ));
    }

    if !pos.is_attacked(ksq, them) {
        if us == WHITE {
            if pos.castling & CASTLE_WK != 0
                && occ & (bb_of(5) | bb_of(6)) == 0
                && !pos.is_attacked(5, them)
                && !pos.is_attacked(6, them)
            {
                list.push(Move::new(4, 6, KING_CASTLE));
            }
            if pos.castling & CASTLE_WQ != 0
                && occ & (bb_of(1) | bb_of(2) | bb_of(3)) == 0
                && !pos.is_attacked(3, them)
                && !pos.is_attacked(2, them)
            {
                list.push(Move::new(4, 2, QUEEN_CASTLE));
            }
        } else {
            if pos.castling & CASTLE_BK != 0
                && occ & (bb_of(61) | bb_of(62)) == 0
                && !pos.is_attacked(61, them)
                && !pos.is_attacked(62, them)
            {
                list.push(Move::new(60, 62, KING_CASTLE));
            }
            if pos.castling & CASTLE_BQ != 0
                && occ & (bb_of(57) | bb_of(58) | bb_of(59)) == 0
                && !pos.is_attacked(59, them)
                && !pos.is_attacked(58, them)
            {
                list.push(Move::new(60, 58, QUEEN_CASTLE));
            }
        }
    }
}

/// Generate only captures and queen promotions, for quiescence search.
pub fn generate_tactical(pos: &Position, list: &mut MoveList) {
    list.clear();
    let t = tables();
    let us = pos.side;
    let them = us ^ 1;
    let occ = pos.all;
    let own = pos.by_color[us as usize];
    let enemy = pos.by_color[them as usize];
    let promo_rank = if us == WHITE { RANK_8 } else { RANK_1 };

    let pawns = pos.by_type[PAWN] & own;
    let mut bb = pawns;
    while bb != 0 {
        let from = pop_lsb(&mut bb);
        let mut caps = t.pawn[us as usize][from as usize] & enemy;
        while caps != 0 {
            let to = pop_lsb(&mut caps);
            if bb_of(to) & promo_rank != 0 {
                list.push(Move::new(from, to, PCAP_Q));
            } else {
                list.push(Move::new(from, to, CAPTURE));
            }
        }
        if pos.ep != NO_SQ && t.pawn[us as usize][from as usize] & bb_of(pos.ep) != 0 {
            let cap_sq = if us == WHITE { pos.ep - 8 } else { pos.ep + 8 };
            if pos.board[cap_sq as usize] == piece_code(them, PAWN) {
                list.push(Move::new(from, pos.ep, EN_PASSANT));
            }
        }
        let to: i32 = from as i32 + if us == WHITE { 8 } else { -8 };
        if (0..64).contains(&to) {
            let to_sq = to as Square;
            if bb_of(to_sq) & promo_rank != 0 && bb_of(to_sq) & occ == 0 {
                list.push(Move::new(from, to_sq, PROMO_Q));
            }
        }
    }

    let mut knights = pos.by_type[KNIGHT] & own;
    while knights != 0 {
        let from = pop_lsb(&mut knights);
        let mut targets = t.knight[from as usize] & enemy;
        while targets != 0 {
            list.push(Move::new(from, pop_lsb(&mut targets), CAPTURE));
        }
    }

    for (ptype, sliders) in [
        (BISHOP, pos.by_type[BISHOP] & own),
        (ROOK, pos.by_type[ROOK] & own),
        (QUEEN, pos.by_type[QUEEN] & own),
    ] {
        let mut bb = sliders;
        while bb != 0 {
            let from = pop_lsb(&mut bb);
            let mut targets = t.attacks_from(ptype, from, occ) & enemy;
            while targets != 0 {
                list.push(Move::new(from, pop_lsb(&mut targets), CAPTURE));
            }
        }
    }

    let ksq = pos.king_sq[us as usize];
    let mut targets = t.king[ksq as usize] & enemy;
    while targets != 0 {
        list.push(Move::new(ksq, pop_lsb(&mut targets), CAPTURE));
    }
}

/// Count leaf nodes, for perft testing.
pub fn perft(pos: &mut Position, depth: u32) -> u64 {
    let mut list = MoveList::default();
    perft_inner(pos, depth, &mut list)
}

fn perft_inner(pos: &mut Position, depth: u32, list: &mut MoveList) -> u64 {
    if depth == 0 {
        return 1;
    }
    generate(pos, list);
    let mut nodes = 0u64;
    let moves: [Move; 256] = list.moves;
    let count = list.len;
    for i in 0..count {
        let mv = moves[i];
        let us = pos.side;
        let u = pos.make(mv);
        if !pos.mover_in_check(us) {
            nodes += if depth == 1 {
                1
            } else {
                perft_inner(pos, depth - 1, list)
            };
        }
        pos.unmake(u);
    }
    nodes
}
