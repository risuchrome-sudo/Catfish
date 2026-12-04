use crate::bitboard::*;
use crate::types::*;
use std::sync::OnceLock;

pub const NO_SQ: Square = 64;

pub const CASTLE_WK: u8 = 1;
pub const CASTLE_WQ: u8 = 2;
pub const CASTLE_BK: u8 = 4;
pub const CASTLE_BQ: u8 = 8;

pub const PIECE_CHARS: [u8; 12] = *b"PNBRQKpnbrqk";

pub struct Zobrist {
    pub pieces: [[u64; 64]; 12],
    pub castling: [u64; 16],
    pub ep: [u64; 64],
    pub side: u64,
}

fn zobrist() -> &'static Zobrist {
    static Z: OnceLock<Zobrist> = OnceLock::new();
    Z.get_or_init(|| {
        let mut rng = 0x2545_F491_4F6C_DD1Du64;
        let mut next = || {
            rng ^= rng >> 12;
            rng ^= rng << 25;
            rng ^= rng >> 27;
            rng.wrapping_mul(0x2545_F491_4F6C_DD1D)
        };
        let mut z = Zobrist {
            pieces: [[0u64; 64]; 12],
            castling: [0u64; 16],
            ep: [0u64; 64],
            side: 0,
        };
        for p in 0..12 {
            for s in 0..64 {
                z.pieces[p][s] = next();
            }
        }
        for c in 0..16 {
            z.castling[c] = next();
        }
        for s in 0..64 {
            z.ep[s] = next();
        }
        z.side = next();
        z
    })
}

#[inline(always)]
fn zk() -> &'static Zobrist {
    zobrist()
}

/// Zobrist keys, for callers that need to update the hash themselves (e.g. null moves).
#[inline(always)]
pub fn zobrist_for_null() -> &'static Zobrist {
    zobrist()
}

#[derive(Clone)]
pub struct Position {
    pub board: [u8; 64],
    pub by_type: [u64; 6],
    pub by_color: [u64; 2],
    pub all: u64,
    pub side: u8,
    pub ep: Square,
    pub castling: u8,
    pub halfmove: u16,
    pub fullmove: u32,
    pub key: u64,
    pub king_sq: [Square; 2],
}

#[derive(Clone, Copy)]
pub struct Undo {
    pub mv: Move,
    pub captured: u8,
    pub castling: u8,
    pub ep: Square,
    pub halfmove: u16,
    pub key: u64,
}

#[inline(always)]
fn castling_mask_for(sq: Square) -> u8 {
    match sq {
        4 => CASTLE_WK | CASTLE_WQ,
        0 => CASTLE_WQ,
        7 => CASTLE_WK,
        60 => CASTLE_BK | CASTLE_BQ,
        56 => CASTLE_BQ,
        63 => CASTLE_BK,
        _ => 0,
    }
}

impl Position {
    pub fn empty() -> Position {
        Position {
            board: [EMPTY; 64],
            by_type: [0; 6],
            by_color: [0; 2],
            all: 0,
            side: WHITE,
            ep: NO_SQ,
            castling: 0,
            halfmove: 0,
            fullmove: 1,
            key: 0,
            king_sq: [NO_SQ; 2],
        }
    }

    pub fn startpos() -> Position {
        Position::from_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
            .expect("valid startpos")
    }

    pub fn from_fen(fen: &str) -> Option<Position> {
        init();
        let z = zk();
        let mut parts = fen.split_whitespace();
        let placement = parts.next()?;
        let side_s = parts.next().unwrap_or("w");
        let castle_s = parts.next().unwrap_or("-");
        let ep_s = parts.next().unwrap_or("-");
        let half = parts.next().and_then(|s| s.parse::<u16>().ok()).unwrap_or(0);
        let full = parts.next().and_then(|s| s.parse::<u32>().ok()).unwrap_or(1);

        let mut pos = Position::empty();
        let mut rank_i: i32 = 7;
        let mut file_i: i32 = 0;
        for ch in placement.bytes() {
            match ch {
                b'/' => {
                    rank_i -= 1;
                    file_i = 0;
                    if rank_i < 0 || file_i != 0 {
                        return None;
                    }
                }
                b'1'..=b'8' => file_i += (ch - b'0') as i32,
                _ => {
                    let idx = PIECE_CHARS.iter().position(|&c| c == ch)?;
                    if !(0..8).contains(&file_i) || !(0..8).contains(&rank_i) {
                        return None;
                    }
                    let sq = make_sq(file_i as u8, rank_i as u8);
                    let color = if idx < 6 { WHITE } else { BLACK };
                    let ptype = idx % 6;
                    pos.put_piece(color, ptype, sq);
                    if ptype == KING {
                        pos.king_sq[color as usize] = sq;
                    }
                    file_i += 1;
                }
            }
        }

        pos.side = match side_s {
            "b" => BLACK,
            _ => WHITE,
        };
        pos.castling = 0;
        if castle_s.contains('K') {
            pos.castling |= CASTLE_WK;
        }
        if castle_s.contains('Q') {
            pos.castling |= CASTLE_WQ;
        }
        if castle_s.contains('k') {
            pos.castling |= CASTLE_BK;
        }
        if castle_s.contains('q') {
            pos.castling |= CASTLE_BQ;
        }
        pos.ep = if ep_s == "-" {
            NO_SQ
        } else {
            parse_sq(ep_s.as_bytes())?
        };
        pos.halfmove = half;
        pos.fullmove = full;

        let mut key = 0u64;
        for sq in 0..64u8 {
            let p = pos.board[sq as usize];
            if p != EMPTY {
                key ^= z.pieces[p as usize][sq as usize];
            }
        }
        key ^= z.castling[pos.castling as usize];
        if pos.ep != NO_SQ {
            key ^= z.ep[pos.ep as usize];
        }
        if pos.side == BLACK {
            key ^= z.side;
        }
        pos.key = key;
        Some(pos)
    }

    pub fn to_fen(&self) -> String {
        let mut s = String::new();
        for r in (0..8).rev() {
            let mut empty = 0;
            for f in 0..8 {
                let p = self.board[make_sq(f, r) as usize];
                if p == EMPTY {
                    empty += 1;
                } else {
                    if empty > 0 {
                        s.push((b'0' + empty) as char);
                        empty = 0;
                    }
                    s.push(PIECE_CHARS[p as usize] as char);
                }
            }
            if empty > 0 {
                s.push((b'0' + empty) as char);
            }
            if r > 0 {
                s.push('/');
            }
        }
        s.push(' ');
        s.push(if self.side == WHITE { 'w' } else { 'b' });
        s.push(' ');
        if self.castling == 0 {
            s.push('-');
        } else {
            if self.castling & CASTLE_WK != 0 {
                s.push('K');
            }
            if self.castling & CASTLE_WQ != 0 {
                s.push('Q');
            }
            if self.castling & CASTLE_BK != 0 {
                s.push('k');
            }
            if self.castling & CASTLE_BQ != 0 {
                s.push('q');
            }
        }
        s.push(' ');
        if self.ep == NO_SQ {
            s.push('-');
        } else {
            s.push_str(&sq_name(self.ep));
        }
        s.push_str(&format!(" {} {}", self.halfmove, self.fullmove));
        s
    }

    #[inline(always)]
    fn put_piece(&mut self, color: u8, ptype: usize, sq: Square) {
        let code = piece_code(color, ptype);
        self.board[sq as usize] = code;
        self.by_type[ptype] |= bb_of(sq);
        self.by_color[color as usize] |= bb_of(sq);
        self.all |= bb_of(sq);
    }

    #[inline(always)]
    fn remove_piece(&mut self, color: u8, ptype: usize, sq: Square) {
        self.board[sq as usize] = EMPTY;
        self.by_type[ptype] &= !bb_of(sq);
        self.by_color[color as usize] &= !bb_of(sq);
        self.all &= !bb_of(sq);
    }

    #[inline(always)]
    pub fn piece_at(&self, sq: Square) -> u8 {
        self.board[sq as usize]
    }

    #[inline(always)]
    pub fn ptype_at(&self, sq: Square) -> Option<usize> {
        let p = self.board[sq as usize];
        if p == EMPTY {
            None
        } else {
            Some((p % 6) as usize)
        }
    }

    #[inline(always)]
    pub fn color_at(&self, sq: Square) -> Option<u8> {
        let p = self.board[sq as usize];
        if p == EMPTY {
            None
        } else {
            Some(p / 6)
        }
    }

    #[inline(always)]
    pub fn occupancy(&self) -> u64 {
        self.all
    }

    pub fn is_attacked(&self, sq: Square, by: u8) -> bool {
        let t = tables();
        let occ = self.all;
        let them = self.by_color[by as usize];
        let pawns = self.by_type[PAWN] & them;
        // A white pawn attacks `sq` if a pawn of ours sits on the squares `sq` is attacked from.
        if t.pawn[(by ^ 1) as usize][sq as usize] & pawns != 0 {
            return true;
        }
        if t.knight[sq as usize] & (self.by_type[KNIGHT] & them) != 0 {
            return true;
        }
        if t.king[sq as usize] & (self.by_type[KING] & them) != 0 {
            return true;
        }
        let bishops = (self.by_type[BISHOP] | self.by_type[QUEEN]) & them;
        if bishops != 0 && t.bishop_attacks(sq, occ) & bishops != 0 {
            return true;
        }
        let rooks = (self.by_type[ROOK] | self.by_type[QUEEN]) & them;
        if rooks != 0 && t.rook_attacks(sq, occ) & rooks != 0 {
            return true;
        }
        false
    }

    #[inline(always)]
    pub fn in_check(&self) -> bool {
        self.is_attacked(self.king_sq[self.side as usize], self.side ^ 1)
    }

    /// After `make`, the side to move has flipped. This asks whether the side that
    /// just moved left its own king in check (i.e. whether that move was illegal).
    #[inline(always)]
    pub fn mover_in_check(&self, mover: u8) -> bool {
        self.is_attacked(self.king_sq[mover as usize], mover ^ 1)
    }

    #[inline(always)]
    pub fn checkers(&self) -> u64 {
        let mut out = 0u64;
        let ksq = self.king_sq[self.side as usize];
        let t = tables();
        let occ = self.all;
        let them = self.by_color[(self.side ^ 1) as usize];
        out |= t.knight[ksq as usize] & self.by_type[KNIGHT] & them;
        out |= t.pawn[(self.side ^ 1) as usize][ksq as usize] & self.by_type[PAWN] & them;
        out |= t.bishop_attacks(ksq, occ) & (self.by_type[BISHOP] | self.by_type[QUEEN]) & them;
        out |= t.rook_attacks(ksq, occ) & (self.by_type[ROOK] | self.by_type[QUEEN]) & them;
        out
    }

    /// Make a pseudo-legal move. Returns the undo record; the caller must check
    /// legality with `in_check()` afterwards and call `unmake` if it was illegal.
    pub fn make(&mut self, mv: Move) -> Undo {
        let z = zk();
        let us = self.side;
        let them = us ^ 1;
        let from = mv.from();
        let to = mv.to();
        let kind = mv.kind();
        let moving = self.board[from as usize];
        let ptype = (moving % 6) as usize;

        let undo = Undo {
            mv,
            captured: EMPTY,
            castling: self.castling,
            ep: self.ep,
            halfmove: self.halfmove,
            key: self.key,
        };

        // Clear old ep / castling from the key.
        if self.ep != NO_SQ {
            self.key ^= z.ep[self.ep as usize];
        }
        self.key ^= z.castling[self.castling as usize];

        let mut captured_new: u8 = EMPTY;

        if kind == EN_PASSANT {
            let cap_sq = if us == WHITE { to - 8 } else { to + 8 };
            self.remove_piece(them, PAWN, cap_sq);
            self.key ^= z.pieces[piece_code(them, PAWN) as usize][cap_sq as usize];
            captured_new = piece_code(them, PAWN);
        } else if mv.is_capture() {
            let cap_piece = self.board[to as usize];
            captured_new = cap_piece;
            let cpt = (cap_piece % 6) as usize;
            self.remove_piece(them, cpt, to);
            self.key ^= z.pieces[cap_piece as usize][to as usize];
        }

        // Move the piece.
        self.remove_piece(us, ptype, from);
        self.key ^= z.pieces[moving as usize][from as usize];

        if mv.is_promotion() {
            let promo = mv.promo_ptype();
            self.put_piece(us, promo, to);
            self.key ^= z.pieces[piece_code(us, promo) as usize][to as usize];
        } else {
            self.put_piece(us, ptype, to);
            self.key ^= z.pieces[moving as usize][to as usize];
        }

        if ptype == KING {
            self.king_sq[us as usize] = to;
            // Castling rook move.
            if kind == KING_CASTLE {
                let (rf, rt) = if us == WHITE { (7, 5) } else { (63, 61) };
                let rook = self.board[rf as usize];
                self.remove_piece(us, ROOK, rf);
                self.put_piece(us, ROOK, rt);
                self.key ^= z.pieces[rook as usize][rf as usize]
                    ^ z.pieces[rook as usize][rt as usize];
            } else if kind == QUEEN_CASTLE {
                let (rf, rt) = if us == WHITE { (0, 3) } else { (56, 59) };
                let rook = self.board[rf as usize];
                self.remove_piece(us, ROOK, rf);
                self.put_piece(us, ROOK, rt);
                self.key ^= z.pieces[rook as usize][rf as usize]
                    ^ z.pieces[rook as usize][rt as usize];
            }
        }

        self.castling &= !castling_mask_for(from) & !castling_mask_for(to);
        self.key ^= z.castling[self.castling as usize];

        self.ep = NO_SQ;
        if kind == DOUBLE_PUSH {
            self.ep = if us == WHITE { from + 8 } else { from - 8 };
            self.key ^= z.ep[self.ep as usize];
        }

        if ptype == PAWN || mv.is_capture() {
            self.halfmove = 0;
        } else {
            self.halfmove += 1;
        }
        if us == BLACK {
            self.fullmove += 1;
        }
        self.side = them;
        self.key ^= z.side;

        // Store the captured piece for unmake.
        let mut u = undo;
        u.captured = captured_new;
        u
    }

    pub fn unmake(&mut self, u: Undo) {
        let z = zk();
        let mv = u.mv;
        let us = self.side ^ 1;
        let them = self.side;
        let from = mv.from();
        let to = mv.to();
        let kind = mv.kind();
        self.side = us;
        self.castling = u.castling;
        self.ep = u.ep;
        self.halfmove = u.halfmove;
        self.key = u.key;
        if us == BLACK {
            self.fullmove -= 1;
        }

        let moved = self.board[to as usize];
        let ptype = if mv.is_promotion() { PAWN } else { (moved % 6) as usize };

        self.remove_piece(us, (moved % 6) as usize, to);
        self.put_piece(us, ptype, from);

        if mv.is_promotion() {
            // board[to] already cleared by remove_piece above; nothing else to do.
        }

        if ptype == KING {
            self.king_sq[us as usize] = from;
            if kind == KING_CASTLE {
                let (rf, rt) = if us == WHITE { (7, 5) } else { (63, 61) };
                let rook = self.board[rt as usize];
                self.remove_piece(us, ROOK, rt);
                self.put_piece(us, ROOK, rf);
                let _ = rook;
            } else if kind == QUEEN_CASTLE {
                let (rf, rt) = if us == WHITE { (0, 3) } else { (56, 59) };
                let rook = self.board[rt as usize];
                self.remove_piece(us, ROOK, rt);
                self.put_piece(us, ROOK, rf);
                let _ = rook;
            }
        }

        if kind == EN_PASSANT {
            let cap_sq = if us == WHITE { to - 8 } else { to + 8 };
            self.put_piece(them, PAWN, cap_sq);
        } else if u.captured != EMPTY {
            let cpt = (u.captured % 6) as usize;
            self.put_piece(them, cpt, to);
        }
        let _ = z;
    }

    /// Make only if legal.
    pub fn make_legal(&mut self, mv: Move) -> Option<Undo> {
        let us = self.side;
        let u = self.make(mv);
        if self.mover_in_check(us) {
            self.unmake(u);
            None
        } else {
            Some(u)
        }
    }

    pub fn is_draw_by_material(&self) -> bool {
        if self.by_type[PAWN] | self.by_type[ROOK] | self.by_type[QUEEN] != 0 {
            return false;
        }
        let minors = popcount(self.by_type[KNIGHT]) + popcount(self.by_type[BISHOP]);
        minors <= 1
            || (minors == 2
                && popcount(self.by_type[KNIGHT]) == 0
                && popcount(self.by_type[BISHOP]) == 2
                && (self.by_type[BISHOP] & 0x55AA_55AA_55AA_55AA).count_ones() == 0
                    || (self.by_type[BISHOP] & 0x55AA_55AA_55AA_55AA).count_ones() == 2)
    }
}
