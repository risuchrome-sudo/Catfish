use crate::types::*;
use std::sync::OnceLock;

pub const FILE_A: u64 = 0x0101_0101_0101_0101;
pub const FILE_H: u64 = FILE_A << 7;
pub const RANK_1: u64 = 0xFF;
pub const RANK_2: u64 = RANK_1 << 8;
pub const RANK_7: u64 = RANK_1 << 48;
pub const RANK_8: u64 = RANK_1 << 56;

#[inline(always)]
pub fn bb_of(sq: Square) -> u64 {
    1u64 << sq
}

#[inline(always)]
pub fn lsb(b: u64) -> Square {
    b.trailing_zeros() as Square
}

#[inline(always)]
pub fn pop_lsb(b: &mut u64) -> Square {
    let s = lsb(*b);
    *b &= *b - 1;
    s
}

#[inline(always)]
pub fn popcount(b: u64) -> u32 {
    b.count_ones()
}

#[inline(always)]
pub fn file_bb(f: u8) -> u64 {
    FILE_A << f
}

#[inline(always)]
pub fn rank_bb(r: u8) -> u64 {
    RANK_1 << (8 * r)
}

/// Shift a bitboard one rank towards the opponent (0 = white moves up).
#[inline(always)]
pub fn shift_up(b: u64, color: u8) -> u64 {
    if color == WHITE {
        b << 8
    } else {
        b >> 8
    }
}

/// All squares attacked by a sliding piece, given a full occupancy mask.
#[inline(always)]
pub fn sliding_attack_static(ptype: usize, sq: Square, occ: u64) -> u64 {
    let dirs: &[(i8, i8); 4] = if ptype == ROOK {
        &[(1, 0), (-1, 0), (0, 1), (0, -1)]
    } else {
        &[(1, 1), (1, -1), (-1, 1), (-1, -1)]
    };
    let f0 = file(sq) as i8;
    let r0 = rank(sq) as i8;
    let mut out = 0u64;
    for &(df, dr) in dirs.iter() {
        let mut f = f0 + df;
        let mut r = r0 + dr;
        while (0..8).contains(&f) && (0..8).contains(&r) {
            let s = make_sq(f as u8, r as u8);
            out |= bb_of(s);
            if occ & bb_of(s) != 0 {
                break;
            }
            f += df;
            r += dr;
        }
    }
    out
}

#[derive(Clone, Copy)]
pub struct Magic {
    pub mask: u64,
    pub magic: u64,
    pub shift: u32,
    pub offset: usize,
}

pub struct Tables {
    rook_magics: [Magic; 64],
    bishop_magics: [Magic; 64],
    rook_table: Vec<u64>,
    bishop_table: Vec<u64>,
    pub knight: [u64; 64],
    pub king: [u64; 64],
    pub pawn: [[u64; 64]; 2],
    pub between: [[u64; 64]; 64],
    pub line: [[u64; 64]; 64],
    pub distance: [[u8; 64]; 64],
}

struct Xorshift(u64);
impl Xorshift {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn sparse(&mut self) -> u64 {
        self.next() & self.next() & self.next()
    }
}

fn relevant_mask(ptype: usize, sq: Square) -> u64 {
    let edges = (RANK_1 | RANK_8) & !rank_bb(rank(sq))
        | (FILE_A | FILE_H) & !file_bb(file(sq));
    sliding_attack_static(ptype, sq, 0) & !edges
}

fn subsets(mask: u64) -> Vec<u64> {
    let mut out = Vec::with_capacity(4096);
    let mut sub = 0u64;
    loop {
        out.push(sub);
        sub = sub.wrapping_sub(mask) & mask;
        if sub == 0 {
            break;
        }
    }
    out
}

fn build_magics(ptype: usize, rng: &mut Xorshift) -> ([Magic; 64], Vec<u64>) {
    let mut magics = [Magic {
        mask: 0,
        magic: 0,
        shift: 0,
        offset: 0,
    }; 64];
    let mut table: Vec<u64> = Vec::with_capacity(102_400);
    for sq in 0..64u8 {
        let mask = relevant_mask(ptype, sq);
        let bits = popcount(mask);
        let size = 1usize << bits;
        let shift = 64 - bits;
        let subs = subsets(mask);
        let mut attacks: Vec<u64> = Vec::with_capacity(subs.len());
        for &sub in &subs {
            attacks.push(sliding_attack_static(ptype, sq, sub));
        }
        let mut used = vec![u64::MAX; size];
        let magic;
        loop {
            let candidate = rng.sparse();
            let mut ok = true;
            for (i, &sub) in subs.iter().enumerate() {
                let idx = (sub.wrapping_mul(candidate) >> shift) as usize;
                if used[idx] == u64::MAX {
                    used[idx] = attacks[i];
                } else if used[idx] != attacks[i] {
                    ok = false;
                    break;
                }
            }
            if ok {
                magic = candidate;
                break;
            }
            for u in used.iter_mut() {
                *u = u64::MAX;
            }
        }
        let offset = table.len();
        table.resize(offset + size, 0);
        for (i, &sub) in subs.iter().enumerate() {
            let idx = (sub.wrapping_mul(magic) >> shift) as usize;
            table[offset + idx] = attacks[i];
        }
        magics[sq as usize] = Magic {
            mask,
            magic,
            shift,
            offset,
        };
    }
    (magics, table)
}

impl Tables {
    fn new() -> Tables {
        let mut rng = Xorshift(0x9E37_79B9_7F4A_7C15);
        let (rook_magics, rook_table) = build_magics(ROOK, &mut rng);
        let (bishop_magics, bishop_table) = build_magics(BISHOP, &mut rng);

        let mut knight = [0u64; 64];
        let mut king = [0u64; 64];
        let mut pawn = [[0u64; 64]; 2];
        let kd: [(i8, i8); 8] = [
            (1, 2),
            (2, 1),
            (2, -1),
            (1, -2),
            (-1, -2),
            (-2, -1),
            (-2, 1),
            (-1, 2),
        ];
        let kingd: [(i8, i8); 8] = [
            (1, 0),
            (1, 1),
            (0, 1),
            (-1, 1),
            (-1, 0),
            (-1, -1),
            (0, -1),
            (1, -1),
        ];
        for sq in 0..64u8 {
            let f0 = file(sq) as i8;
            let r0 = rank(sq) as i8;
            for &(df, dr) in kd.iter() {
                let (f, r) = (f0 + df, r0 + dr);
                if (0..8).contains(&f) && (0..8).contains(&r) {
                    knight[sq as usize] |= bb_of(make_sq(f as u8, r as u8));
                }
            }
            for &(df, dr) in kingd.iter() {
                let (f, r) = (f0 + df, r0 + dr);
                if (0..8).contains(&f) && (0..8).contains(&r) {
                    king[sq as usize] |= bb_of(make_sq(f as u8, r as u8));
                }
            }
            for (color, dr) in [(WHITE, 1i8), (BLACK, -1i8)] {
                let r = r0 + dr;
                if (0..8).contains(&r) {
                    for df in [-1i8, 1] {
                        let f = f0 + df;
                        if (0..8).contains(&f) {
                            pawn[color as usize][sq as usize] |=
                                bb_of(make_sq(f as u8, r as u8));
                        }
                    }
                }
            }
        }

        let mut between = [[0u64; 64]; 64];
        let mut line = [[0u64; 64]; 64];
        let mut distance = [[0u8; 64]; 64];
        for a in 0..64u8 {
            for b in 0..64u8 {
                let da = (file(a) as i8 - file(b) as i8).unsigned_abs();
                let db = (rank(a) as i8 - rank(b) as i8).unsigned_abs();
                distance[a as usize][b as usize] = da.max(db);
            }
        }
        for a in 0..64u8 {
            for b in 0..64u8 {
                if a == b {
                    line[a as usize][b as usize] = bb_of(a);
                    continue;
                }
                let df = file(b) as i8 - file(a) as i8;
                let dr = rank(b) as i8 - rank(a) as i8;
                let aligned_rook = df == 0 || dr == 0;
                let aligned_bishop = df.abs() == dr.abs();
                if aligned_rook || aligned_bishop {
                    let ptype = if aligned_rook { ROOK } else { BISHOP };
                    between[a as usize][b as usize] =
                        sliding_attack_static(ptype, a, 0) & sliding_attack_static(ptype, b, 0);
                    line[a as usize][b as usize] = (sliding_attack_static(ptype, a, bb_of(b))
                        | sliding_attack_static(ptype, b, bb_of(a)))
                        | bb_of(a)
                        | bb_of(b);
                }
            }
        }

        Tables {
            rook_magics,
            bishop_magics,
            rook_table,
            bishop_table,
            knight,
            king,
            pawn,
            between,
            line,
            distance,
        }
    }

    #[inline(always)]
    pub fn rook_attacks(&self, sq: Square, occ: u64) -> u64 {
        let m = &self.rook_magics[sq as usize];
        let idx = ((occ & m.mask).wrapping_mul(m.magic) >> m.shift) as usize;
        self.rook_table[m.offset + idx]
    }

    #[inline(always)]
    pub fn bishop_attacks(&self, sq: Square, occ: u64) -> u64 {
        let m = &self.bishop_magics[sq as usize];
        let idx = ((occ & m.mask).wrapping_mul(m.magic) >> m.shift) as usize;
        self.bishop_table[m.offset + idx]
    }

    #[inline(always)]
    pub fn queen_attacks(&self, sq: Square, occ: u64) -> u64 {
        self.rook_attacks(sq, occ) | self.bishop_attacks(sq, occ)
    }

    #[inline(always)]
    pub fn attacks_from(&self, ptype: usize, sq: Square, occ: u64) -> u64 {
        match ptype {
            KNIGHT => self.knight[sq as usize],
            BISHOP => self.bishop_attacks(sq, occ),
            ROOK => self.rook_attacks(sq, occ),
            QUEEN => self.queen_attacks(sq, occ),
            KING => self.king[sq as usize],
            _ => 0,
        }
    }
}

static TABLES: OnceLock<Tables> = OnceLock::new();

/// Force table initialisation. Cheap to call repeatedly.
pub fn init() {
    TABLES.get_or_init(Tables::new);
}

#[inline(always)]
pub fn tables() -> &'static Tables {
    TABLES.get_or_init(Tables::new)
}
