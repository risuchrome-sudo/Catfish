pub type Bitboard = u64;
pub type Square = u8;

pub const WHITE: u8 = 0;
pub const BLACK: u8 = 1;

pub const PAWN: usize = 0;
pub const KNIGHT: usize = 1;
pub const BISHOP: usize = 2;
pub const ROOK: usize = 3;
pub const QUEEN: usize = 4;
pub const KING: usize = 5;
pub const PIECE_N: usize = 6;

/// Value stored in `Position::board` for an empty square.
pub const EMPTY: u8 = 12;

#[inline(always)]
pub fn piece_code(color: u8, ptype: usize) -> u8 {
    color * 6 + ptype as u8
}

#[inline(always)]
pub fn file(sq: Square) -> u8 {
    sq & 7
}

#[inline(always)]
pub fn rank(sq: Square) -> u8 {
    sq >> 3
}

#[inline(always)]
pub fn make_sq(f: u8, r: u8) -> Square {
    r * 8 + f
}

#[inline(always)]
pub fn mirror_sq(sq: Square) -> Square {
    sq ^ 56
}

pub fn sq_name(sq: Square) -> String {
    let mut s = String::with_capacity(2);
    s.push((b'a' + file(sq)) as char);
    s.push((b'1' + rank(sq)) as char);
    s
}

pub fn parse_sq(bytes: &[u8]) -> Option<Square> {
    if bytes.len() < 2 {
        return None;
    }
    let f = bytes[0].wrapping_sub(b'a');
    let r = bytes[1].wrapping_sub(b'1');
    if f < 8 && r < 8 {
        Some(make_sq(f, r))
    } else {
        None
    }
}

// Move kinds, packed into 4 bits.
pub const QUIET: u8 = 0;
pub const DOUBLE_PUSH: u8 = 1;
pub const KING_CASTLE: u8 = 2;
pub const QUEEN_CASTLE: u8 = 3;
pub const CAPTURE: u8 = 4;
pub const EN_PASSANT: u8 = 5;
pub const PROMO_N: u8 = 6;
pub const PROMO_B: u8 = 7;
pub const PROMO_R: u8 = 8;
pub const PROMO_Q: u8 = 9;
pub const PCAP_N: u8 = 10;
pub const PCAP_B: u8 = 11;
pub const PCAP_R: u8 = 12;
pub const PCAP_Q: u8 = 13;

#[derive(Copy, Clone, PartialEq, Eq, Debug, Default)]
pub struct Move(pub u16);

impl Move {
    pub const NULL: Move = Move(0);

    #[inline(always)]
    pub fn new(from: Square, to: Square, kind: u8) -> Move {
        Move(((kind as u16) << 12) | ((to as u16) << 6) | from as u16)
    }

    #[inline(always)]
    pub fn from(self) -> Square {
        (self.0 & 63) as Square
    }

    #[inline(always)]
    pub fn to(self) -> Square {
        ((self.0 >> 6) & 63) as Square
    }

    #[inline(always)]
    pub fn kind(self) -> u8 {
        (self.0 >> 12) as u8
    }

    #[inline(always)]
    pub fn is_promotion(self) -> bool {
        let k = self.kind();
        (PROMO_N..=PCAP_Q).contains(&k)
    }

    #[inline(always)]
    pub fn is_capture(self) -> bool {
        matches!(
            self.kind(),
            CAPTURE | EN_PASSANT | PCAP_N | PCAP_B | PCAP_R | PCAP_Q
        )
    }

    #[inline(always)]
    pub fn promo_ptype(self) -> usize {
        match self.kind() {
            PROMO_N | PCAP_N => KNIGHT,
            PROMO_B | PCAP_B => BISHOP,
            PROMO_R | PCAP_R => ROOK,
            _ => QUEEN,
        }
    }

    pub fn uci(self) -> String {
        let mut s = sq_name(self.from());
        s.push_str(&sq_name(self.to()));
        if self.is_promotion() {
            let c = match self.promo_ptype() {
                KNIGHT => 'n',
                BISHOP => 'b',
                ROOK => 'r',
                _ => 'q',
            };
            s.push(c);
        }
        s
    }
}

/// Parse a coordinate move such as "e2e4" or "e7e8q".
pub fn parse_move(s: &str) -> Option<Move> {
    let b = s.as_bytes();
    if b.len() < 4 {
        return None;
    }
    let from = parse_sq(&b[0..2])?;
    let to = parse_sq(&b[2..4])?;
    let kind = if b.len() > 4 {
        match b[4] {
            b'n' => PROMO_N,
            b'b' => PROMO_B,
            b'r' => PROMO_R,
            _ => PROMO_Q,
        }
    } else {
        QUIET
    };
    Some(Move::new(from, to, kind))
}
