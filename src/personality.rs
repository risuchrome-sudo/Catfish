use crate::bitboard::*;
use crate::board::*;
use crate::movegen::{generate, MoveList};
use crate::see::see;
use crate::types::*;

/// Catfish's playing style. The evaluation is untouched; this only decides
/// which phase of play to favour and how to break near-equal moves.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Mode {
    Positional,
    Aggressive,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Features {
    /// How much attacking potential the side to move has around the enemy king.
    pub attack_score: i32,
    /// 0 = opening, 1 = middlegame/transition, 2 = endgame.
    pub phase: i32,
    /// Legal moves that give check.
    pub checks: i32,
    /// Developed minor pieces: ours minus theirs.
    pub dev_lead: i32,
}

pub struct Personality {
    pub enabled: bool,
    pub mode: Mode,
    pub intensity: f32,
    /// Attack score needed to enter aggressive mode.
    pub enter: i32,
    /// Score below which aggressive mode returns to positional play.
    pub exit: i32,
    /// Centipawn allowance for choosing a more forcing move in aggressive mode.
    pub aggro_margin: i32,
    /// Centipawn allowance for choosing a developing move in positional mode.
    pub positional_margin: i32,
    pub last: Features,
}

impl Default for Personality {
    fn default() -> Personality {
        Personality {
            enabled: true,
            mode: Mode::Positional,
            intensity: 0.0,
            enter: 55,
            exit: 35,
            aggro_margin: 12,
            positional_margin: 4,
            last: Features::default(),
        }
    }
}

impl Personality {
    /// Re-evaluate the position and switch modes with hysteresis: aggressive
    /// mode is entered at `enter` and only left once the attack features fall
    /// back below `exit`, so the engine does not flip every move.
    pub fn update(&mut self, pos: &Position) {
        let f = analyze(pos);
        self.last = f;
        if !self.enabled {
            self.mode = Mode::Positional;
            self.intensity = 0.0;
            return;
        }
        if f.phase == 0 {
            self.mode = Mode::Positional;
        } else if self.mode == Mode::Aggressive {
            if f.attack_score <= self.exit || f.phase == 0 {
                self.mode = Mode::Positional;
            }
        } else if f.attack_score >= self.enter && f.phase >= 1 {
            self.mode = Mode::Aggressive;
        }
        self.intensity = if self.mode == Mode::Aggressive {
            ((f.attack_score - self.exit) as f32 / (self.enter - self.exit).max(1) as f32)
                .clamp(0.0, 1.5)
        } else {
            0.0
        };
    }

    /// Margin used for near-equal root move choice in the current mode.
    pub fn margin(&self) -> i32 {
        if !self.enabled {
            return 0;
        }
        match self.mode {
            Mode::Aggressive => self.aggro_margin,
            Mode::Positional => self.positional_margin,
        }
    }
}

fn non_pawn_pieces(pos: &Position) -> i32 {
    let mut n = 0;
    for t in [KNIGHT, BISHOP, ROOK, QUEEN] {
        n += pos.by_type[t].count_ones() as i32;
    }
    n
}

/// Measure attacking chances for the side to move around the enemy king.
pub fn analyze(pos: &Position) -> Features {
    let us = pos.side;
    let them = us ^ 1;
    let t = tables();
    let occ = pos.all;
    let our = pos.by_color[us as usize];
    let their = pos.by_color[them as usize];
    let ek = pos.king_sq[them as usize];
    let zone = t.king[ek as usize] | bb_of(ek);

    let mut attackers = 0;
    let mut knock = 0;
    let mut bb = pos.by_type[PAWN] & our;
    while bb != 0 {
        let sq = pop_lsb(&mut bb);
        if t.pawn[us as usize][sq as usize] & zone != 0 {
            attackers += 1;
        }
    }
    let mut bb = pos.by_type[KNIGHT] & our;
    while bb != 0 {
        let sq = pop_lsb(&mut bb);
        if t.knight[sq as usize] & zone != 0 {
            knock += 1;
        }
    }
    for ptype in [BISHOP, ROOK, QUEEN] {
        let mut bb = pos.by_type[ptype] & our;
        while bb != 0 {
            let sq = pop_lsb(&mut bb);
            if t.attacks_from(ptype, sq, occ) & zone != 0 {
                knock += if ptype == QUEEN { 2 } else { 1 };
            }
        }
    }
    attackers += (knock / 2).min(3);

    let n = non_pawn_pieces(pos);
    let ekf = file(ek) as i8;
    let ekr = rank(ek) as i8;
    // Pawns shielding the enemy king: the rank in front of it, on the king
    // file and its neighbours.
    let mut shield = 0;
    let front = if them == WHITE { ekr + 1 } else { ekr - 1 };
    if (0..8).contains(&front) {
        for df in -1i8..=1 {
            let f = ekf + df;
            if !(0..8).contains(&f) {
                continue;
            }
            let sq = make_sq(f as u8, front as u8);
            let p = pos.board[sq as usize];
            if p != EMPTY && p / 6 == them && (p % 6) as usize == PAWN {
                shield += 1;
            }
        }
    }
    let shield_defects = 3 - shield;

    // Files near the enemy king that are open to our rooks/queens.
    let mut open_files = 0;
    for df in -1i8..=1 {
        let f = ekf + df;
        if !(0..8).contains(&f) {
            continue;
        }
        let fb = file_bb(f as u8);
        if (pos.by_type[PAWN] & their & fb) == 0
            && (pos.by_type[ROOK] | pos.by_type[QUEEN]) & our & fb != 0
        {
            open_files += 1;
        }
    }

    // Legal checks and sacrificial checks available right now.
    let mut list = MoveList::default();
    generate(pos, &mut list);
    let mut checks = 0;
    let mut sac_checks = 0;
    let mut tmp = pos.clone();
    for &mv in list.as_slice() {
        let u = tmp.make(mv);
        if tmp.mover_in_check(us) {
            tmp.unmake(u);
            continue;
        }
        if tmp.in_check() {
            checks += 1;
            if mv.is_capture() && see(pos, mv) < -50 {
                sac_checks += 1;
            }
        }
        tmp.unmake(u);
    }

    // Development: minor pieces off the back rank.
    let home_back = |c: u8| -> u64 {
        if c == WHITE {
            rank_bb(0)
        } else {
            rank_bb(7)
        }
    };
    let dev = |c: u8, p: &Position| -> i32 {
        let minors = (p.by_type[KNIGHT] | p.by_type[BISHOP]) & p.by_color[c as usize];
        (minors & !home_back(c)).count_ones() as i32
    };
    let dev_lead = dev(us, pos) - dev(them, pos);

    let phase = if n <= 6 {
        2
    } else if pos.fullmove <= 10 && dev_lead.abs() <= 1 {
        0
    } else {
        1
    };

    let king_stuck = pos.fullmove > 10 && (ekf - 4).abs() <= 1 && ekr != if them == WHITE { 0 } else { 7 };
    let mut score = attackers * 9
        + shield_defects * 7
        + open_files * 10
        + (checks * 3).min(12)
        + sac_checks * 6
        + dev_lead * 3
        + if king_stuck { 10 } else { 0 };
    if pos.by_type[QUEEN] & our == 0 {
        score = score * 6 / 10;
    }
    if phase == 2 {
        score = score * 6 / 10;
    }

    Features {
        attack_score: score,
        phase,
        checks,
        dev_lead,
    }
}

/// Ordering bonus for a root move under the current mode. It only influences
/// search order and near-equal tie-breaking; it never replaces a searched score.
pub fn move_prior(pos: &Position, mv: Move, mode: Mode) -> i32 {
    let us = pos.side;
    let them = us ^ 1;
    let ptype = (pos.board[mv.from() as usize] % 6) as usize;
    let ek = pos.king_sq[them as usize];
    let ekr = rank(ek);
    let from = mv.from();
    let to = mv.to();
    match mode {
        Mode::Aggressive => {
            let mut p = 0;
            let mut tmp = pos.clone();
            let u = tmp.make(mv);
            let legal = !tmp.mover_in_check(us);
            let gives_check = legal && tmp.in_check();
            let king_zone = tables().king[ek as usize] | bb_of(ek);
            tmp.unmake(u);
            if !legal {
                return 0;
            }
            if gives_check {
                p += 30;
            }
            if mv.is_capture() && (king_zone & bb_of(to) != 0 || see(pos, mv) >= 0) {
                p += 15;
            }
            if gives_check && mv.is_capture() && see(pos, mv) < 0 {
                p += 20;
            }
            if ptype == PAWN && !mv.is_capture() {
                let dir = if us == WHITE { 1i8 } else { -1i8 };
                let nf = (file(to) as i8 - file(ek) as i8).abs();
                let nr = (rank(to) as i8 - ekr as i8) * dir;
                if nf <= 2 && nr >= -1 {
                    p += 12;
                }
            }
            if ptype == QUEEN || ptype == ROOK {
                let nf = (file(to) as i8 - file(ek) as i8).abs();
                if nf <= 1 {
                    p += 8;
                }
            }
            p
        }
        Mode::Positional => {
            let mut p = 0;
            if mv.kind() == KING_CASTLE || mv.kind() == QUEEN_CASTLE {
                p += 20;
            }
            let home = if us == WHITE { 0 } else { 7 };
            if matches!(ptype, KNIGHT | BISHOP) && rank(from) == home {
                p += 14;
            }
            if ptype == PAWN && !mv.is_capture() {
                let nf = (file(to) as f32 - 3.5).abs();
                if nf <= 1.0 {
                    p += 8;
                }
            }
            if ptype == ROOK || ptype == QUEEN {
                if mv.is_capture() && see(pos, mv) < 0 {
                    p -= 10;
                }
            }
            p
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn attack_features_and_hysteresis() {
        crate::bitboard::init();
        // White queen and knight aimed at a bare black king: aggressive.
        let pos = Position::from_fen("6k1/5ppp/8/8/8/2N5/8/4Q1K1 w - - 0 20").unwrap();
        let f = analyze(&pos);
        assert!(f.attack_score > 0);
        let mut pers = Personality::default();
        pers.enter = f.attack_score;
        pers.exit = f.attack_score - 1;
        pers.update(&pos);
        assert_eq!(pers.mode, Mode::Aggressive);

        // Quiet symmetric start: positional.
        let start = Position::startpos();
        let mut p2 = Personality::default();
        p2.update(&start);
        assert_eq!(p2.mode, Mode::Positional);
        assert_eq!(p2.last.phase, 0);
    }
}
