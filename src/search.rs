use crate::board::*;
use crate::movegen::*;
use crate::personality::{self, Personality};
use crate::tt::*;
use crate::types::*;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Instant;

pub const MAX_PLY: usize = 128;
pub const INF: i32 = 32000;
pub const MATE: i32 = 31000;
pub const MATE_THRESHOLD: i32 = MATE - 200;

#[derive(Clone, Copy, Default)]
pub struct Limits {
    pub depth: Option<i32>,
    pub movetime: Option<u64>,
    pub nodes: Option<u64>,
    pub wtime: Option<u64>,
    pub btime: Option<u64>,
    pub winc: Option<u64>,
    pub binc: Option<u64>,
    pub movestogo: Option<u32>,
    pub infinite: bool,
}

/// Search constants that were originally tuned against the hand-written
/// evaluation. The ported net scores on Stockfish's own scale, so these are
/// overridable at runtime through the `Tune` UCI option, which lets a sweep
/// test margins without a rebuild per configuration.
#[derive(Clone, Copy)]
pub struct Tune {
    pub rfp_imp: i32,
    pub rfp: i32,
    pub razor: i32,
    pub fut: i32,
    pub lmp_imp: i32,
    pub lmp: i32,
    pub lmr_num: f32,
    pub lmr_den: f32,
    pub nmp_base: i32,
    pub nmp_div: i32,
    pub hist_div: i32,
    /// Opt-in search features that measured no gain on 800 and 200 games
    /// respectively, so they stay off unless a sweep switches them on.
    pub iir: bool,
    pub se: bool,
    /// Draws score as -contempt for the side to move, so the search prefers
    /// lines with more winning chances over dead-equal ones. 0 = off.
    pub contempt: i32,
    /// Adaptive playing personality (positional vs aggressive mode).
    pub personality: bool,
    pub aggro_margin: i32,
    pub pos_margin: i32,
    pub aggro_enter: i32,
    pub aggro_exit: i32,
    /// Hand-evaluation weights (`ev_*` keys), used by the active `EvalType`.
    pub eval: crate::eval::EvalParams,
}

impl Default for Tune {
    fn default() -> Tune {
        Tune {
            rfp_imp: 70,
            rfp: 90,
            razor: 300,
            fut: 100,
            lmp_imp: 6,
            lmp: 4,
            lmr_num: 0.75,
            lmr_den: 2.25,
            nmp_base: 3,
            nmp_div: 6,
            hist_div: 8_000,
            iir: false,
            se: false,
            contempt: 0,
            personality: true,
            aggro_margin: 12,
            pos_margin: 4,
            aggro_enter: 55,
            aggro_exit: 35,
            eval: crate::eval::EvalParams::default(),
        }
    }
}

impl Tune {
    fn lmr_table(&self) -> [[i32; 64]; 64] {
        let mut lmr = [[0i32; 64]; 64];
        for d in 1..64 {
            for m in 1..64 {
                lmr[d][m] =
                    (self.lmr_num + (d as f32).ln() * (m as f32).ln() / self.lmr_den).round() as i32;
            }
        }
        lmr
    }
}

/// Exact identity of a position: the zobrist key plus the full board, side to
/// move, castling rights and en passant square. Stored continuations are only
/// reused when every field matches the actual board.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct PosSig {
    key: u64,
    board: [u8; 64],
    side: u8,
    castling: u8,
    ep: u8,
}

impl PosSig {
    fn of(pos: &Position) -> PosSig {
        PosSig {
            key: pos.key,
            board: pos.board,
            side: pos.side,
            castling: pos.castling,
            ep: pos.ep,
        }
    }
}

/// One anticipated continuation: at a position where it is our turn, the
/// expected moves (ours first, then the reply, ...), with its score and depth.
/// Several may be kept (along the principal variation, at different depths, and
/// as alternatives at the same position).
#[derive(Clone)]
struct Anticipated {
    sig: PosSig,
    moves: Vec<Move>,
    score: i32,
    depth: i32,
    /// Zobrist keys of our-turn positions on the path from the search root.
    ancestors: Vec<u64>,
    stamp: u64,
}

/// Cap on retained continuations; the oldest are dropped first.
const MAX_CONTINUATIONS: usize = 64;
/// A new continuation at an existing position replaces the old one only when it
/// is deeper, or equal depth and at least this many centipawns better.
const REPLACE_MARGIN: i32 = 8;
/// Alternative continuations kept at one position must not trail the best by more.
const ALT_MARGIN: i32 = 40;
const MAX_PER_POSITION: usize = 3;

/// Merge the continuations produced by one search into the store. Returns the
/// replaced (old move, new move, old score, new score) entries for logging.
fn merge_continuations(
    store: &mut Vec<Anticipated>,
    chain: Vec<Anticipated>,
    stamp: u64,
) -> Vec<(PosSig, Move, Move, i32, i32)> {
    if chain.is_empty() {
        return Vec::new();
    }
    let new_keys: Vec<u64> = chain.iter().map(|c| c.sig.key).collect();
    let mut replaced_keys: Vec<u64> = Vec::new();
    let mut log: Vec<(PosSig, Move, Move, i32, i32)> = Vec::new();

    for mut nc in chain {
        nc.stamp = stamp;
        if let Some(existing) = store
            .iter_mut()
            .find(|a| a.sig == nc.sig && a.moves.first() == nc.moves.first())
        {
            if nc.depth >= existing.depth {
                existing.moves = nc.moves;
                existing.score = nc.score;
                existing.depth = nc.depth;
                existing.ancestors = nc.ancestors;
                existing.stamp = stamp;
            }
            continue;
        }
        // Any other move stored at this position?
        let existing_best = store
            .iter()
            .filter(|a| a.sig == nc.sig)
            .max_by_key(|a| (a.score, a.depth))
            .map(|a| (a.moves.first().copied().unwrap_or(Move::NULL), a.score, a.depth));
        match existing_best {
            None => store.push(nc),
            Some((old_mv, old_score, old_depth)) => {
                // Replace only when the alternative is at least as deep and
                // sufficiently better in Catfish's own evaluation.
                let better =
                    nc.depth >= old_depth && nc.score >= old_score + REPLACE_MARGIN;
                if better {
                    replaced_keys.push(nc.sig.key);
                    log.push((nc.sig, old_mv, nc.moves[0], old_score, nc.score));
                    // Invalidate branches that started with the old move.
                    store.retain(|a| {
                        !(a.sig == nc.sig && a.moves.first() != nc.moves.first())
                    });
                    store.push(nc);
                } else if nc.score >= old_score - ALT_MARGIN {
                    let count = store.iter().filter(|a| a.sig == nc.sig).count();
                    if count >= MAX_PER_POSITION {
                        if let Some(wi) = store
                            .iter()
                            .enumerate()
                            .filter(|(_, a)| a.sig == nc.sig)
                            .min_by_key(|(_, a)| (a.score, a.depth, a.stamp))
                            .map(|(i, _)| i)
                        {
                            store.remove(wi);
                        }
                    }
                    store.push(nc);
                }
            }
        }
    }

    // Keep only continuations that lie on the new expected path or branch off
    // it, and drop descendants of any parent whose move was replaced.
    store.retain(|a| {
        let on_chain = new_keys.contains(&a.sig.key);
        let anchored = !a.ancestors.is_empty()
            && a.ancestors.iter().all(|k| new_keys.contains(k))
            && !a.ancestors.iter().any(|k| replaced_keys.contains(k));
        on_chain || anchored
    });
    // Cap the store: drop the oldest entries, never the ones just built.
    while store.len() > MAX_CONTINUATIONS {
        if let Some(wi) = store
            .iter()
            .enumerate()
            .min_by_key(|(_, a)| (a.stamp, -a.depth))
            .map(|(i, _)| i)
        {
            store.remove(wi);
        } else {
            break;
        }
    }
    log
}

pub struct Searcher {
    pub tt: Arc<TT>,
    threads: usize,
    tune: Tune,
    killers: [[Move; 2]; MAX_PLY + 2],
    history: [[[i32; 64]; 64]; 2],
    counter: [[Move; 64]; 64],
    prev_moves: [Move; MAX_PLY + 2],
    prev_pieces: [u8; MAX_PLY + 2],
    /// Continuation history, indexed [prev piece][prev to][piece][to]. Rewards a
    /// quiet move that has often been good right after the same opponent reply.
    cont_hist: Box<[i32; 6 * 64 * 6 * 64]>,
    /// Move excluded at each ply, used by the singular-extension probe.
    excl: [Move; MAX_PLY + 2],
    /// Static eval of the position at each ply, so a node knows whether the
    /// side to move is improving (eval up relative to its own previous turn).
    static_stack: [i32; MAX_PLY + 2],
    lmr: [[i32; 64]; 64],
    /// Learned evaluation: on/off, per-ply accumulators, per-ply board copies.
    nnue_on: bool,
    /// Average the learned and hand-written evaluations instead of picking one.
    blend: bool,
    /// Use the ported Stockfish network instead of our own evaluation.
    sfnet: bool,
    /// What the last `EvalType` asked for, kept so a later net load can honour it.
    sfnet_wanted: bool,
    /// Diagnostics: recompute instead of using accumulators, and check them.
    sf_full: bool,
    sf_verify: bool,
    acc: Vec<i32>,
    /// Ported Stockfish network accumulators, two perspectives per ply.
    sf_acc: Vec<i16>,
    /// The feature lists those accumulators were built from.
    sf_feat: Vec<[crate::sfnet::Feats; 2]>,
    snap: Vec<[u8; 64]>,
    pv_table: [[Move; MAX_PLY]; MAX_PLY],
    pv_len: [usize; MAX_PLY],
    root_pv: [Move; MAX_PLY],
    root_pv_len: usize,
    key_stack: Vec<u64>,
    pub nodes: u64,
    pub stop: Arc<AtomicBool>,
    start: Instant,
    deadline: Option<Instant>,
    soft_deadline: Option<Instant>,
    max_nodes: Option<u64>,
    pub max_depth: i32,
    pub best_move: Move,
    pub best_score: i32,
    pub completed_depth: i32,
    pub verbose: bool,
    personality: Personality,
    anticipate: Vec<Anticipated>,
    ant_matched: bool,
    ant_stamp: u64,
}

#[inline(always)]
fn is_capture_or_promo(mv: Move) -> bool {
    mv.is_capture() || mv.is_promotion()
}

const MVV: [i32; 6] = [100, 320, 330, 500, 950, 20000];

impl Searcher {
    pub fn new(hash_mb: usize) -> Searcher {
        let tune = Tune::default();
        Searcher {
            tt: Arc::new(TT::new(hash_mb)),
            threads: 1,
            tune,
            killers: [[Move::NULL; 2]; MAX_PLY + 2],
            history: [[[0i32; 64]; 64]; 2],
            counter: [[Move::NULL; 64]; 64],
            prev_moves: [Move::NULL; MAX_PLY + 2],
            prev_pieces: [0; MAX_PLY + 2],
            cont_hist: Box::new([0; 6 * 64 * 6 * 64]),
            excl: [Move::NULL; MAX_PLY + 2],
            static_stack: [0; MAX_PLY + 2],
            lmr: tune.lmr_table(),
            // The learned evaluation is opt-in: it is only enabled when a net
            // has been shown to beat the hand-written one in a match.
            nnue_on: false,
            blend: false,
            sfnet: false,
            sfnet_wanted: false,
            sf_full: std::env::var_os("CATFISH_SFNET_FULL").is_some(),
            sf_verify: std::env::var_os("CATFISH_SFNET_VERIFY").is_some(),
            acc: vec![0i32; (MAX_PLY + 2) * 2 * crate::nnue::HIDDEN],
            sf_acc: vec![0i16; (MAX_PLY + 2) * 2 * crate::sfnet::HDL],
            sf_feat: vec![[crate::sfnet::Feats::default(); 2]; MAX_PLY + 2],
            snap: vec![[0u8; 64]; MAX_PLY + 2],
            pv_table: [[Move::NULL; MAX_PLY]; MAX_PLY],
            pv_len: [0; MAX_PLY],
            root_pv: [Move::NULL; MAX_PLY],
            root_pv_len: 0,
            key_stack: Vec::with_capacity(1024),
            nodes: 0,
            stop: Arc::new(AtomicBool::new(false)),
            start: Instant::now(),
            deadline: None,
            soft_deadline: None,
            max_nodes: None,
            max_depth: MAX_PLY as i32 - 2,
            best_move: Move::NULL,
            best_score: 0,
            completed_depth: 0,
            verbose: true,
            personality: Personality::default(),
            anticipate: Vec::new(),
            ant_matched: false,
            ant_stamp: 0,
        }
    }

    pub fn set_history(&mut self, keys: Vec<u64>) {
        self.key_stack = keys;
    }

    #[inline(always)]
    fn stop_requested(&mut self) -> bool {
        if self.stop.load(Ordering::Relaxed) {
            return true;
        }
        if let Some(max) = self.max_nodes {
            if self.nodes >= max {
                self.stop.store(true, Ordering::Relaxed);
                return true;
            }
        }
        if self.nodes & 1023 == 0 {
            let now = Instant::now();
            if let Some(sdl) = self.soft_deadline {
                if now >= sdl {
                    self.stop.store(true, Ordering::Relaxed);
                    return true;
                }
            }
            if let Some(dl) = self.deadline {
                if now >= dl {
                    self.stop.store(true, Ordering::Relaxed);
                    return true;
                }
            }
        }
        false
    }

    fn soft_time_up(&self) -> bool {
        if let Some(dl) = self.soft_deadline {
            Instant::now() >= dl
        } else {
            false
        }
    }

    fn is_repetition(&self, key: u64, halfmove: u16) -> bool {
        let back = (halfmove as usize).min(self.key_stack.len());
        let n = self.key_stack.len();
        let start = n.saturating_sub(back);
        let mut i = n;
        while i > start {
            i -= 1;
            if self.key_stack[i] == key {
                return true;
            }
        }
        false
    }

    fn cont_index(prev_piece: u8, prev_to: u8, piece: usize, to: u8) -> usize {
        ((prev_piece as usize * 64 + prev_to as usize) * 6 + piece) * 64 + to as usize
    }

    fn order_moves(
        &self,
        pos: &Position,
        list: &MoveList,
        tt_move: Move,
        ply: usize,
        prev: Move,
        scores: &mut [i32; 256],
    ) {
        let side = pos.side as usize;
        let counter_move = if prev == Move::NULL {
            Move::NULL
        } else {
            self.counter[prev.from() as usize][prev.to() as usize]
        };
        let prev_piece = self.prev_pieces[ply];
        let prev_to = if prev == Move::NULL { 0 } else { prev.to() };
        // Continuation history terms are large integers; keep them below the
        // hard-coded ordering slots by scaling them down.
        let cont_scale = |v: i32| (v / 64).clamp(-5_000_000, 5_000_000);
        for i in 0..list.len {
            let mv = list.moves[i];
            let s = if mv == tt_move {
                20_000_000
            } else if mv.is_capture() {
                let see = crate::see::see(pos, mv);
                if see >= 0 {
                    10_000_000 + see.min(4000)
                } else {
                    // Losing captures rank below quiet moves that look promising.
                    -1_000_000 + see
                }
            } else if mv.is_promotion() {
                9_000_000 + MVV[mv.promo_ptype()]
            } else if mv == self.killers[ply][0] {
                8_000_000
            } else if mv == counter_move {
                7_500_000
                    + self.history[side][mv.from() as usize][mv.to() as usize].min(500_000)
            } else if mv == self.killers[ply][1] {
                7_000_000
            } else {
                let piece = (pos.board[mv.from() as usize] as usize) % 6;
                let cont = Self::cont_index(prev_piece, prev_to, piece, mv.to());
                self.history[side][mv.from() as usize][mv.to() as usize]
                    + cont_scale(self.cont_hist[cont])
            };
            scores[i] = s;
        }
    }

    #[inline(always)]
    fn pick_next(list: &mut MoveList, scores: &mut [i32; 256], start: usize) -> Move {
        let mut best = start;
        for i in (start + 1)..list.len {
            if scores[i] > scores[best] {
                best = i;
            }
        }
        if best != start {
            list.moves.swap(start, best);
            scores.swap(start, best);
        }
        list.moves[start]
    }

    fn qsearch(&mut self, pos: &mut Position, mut alpha: i32, beta: i32, ply: usize) -> i32 {
        self.nodes += 1;
        if self.stop_requested() {
            return 0;
        }
        self.pv_len[ply] = 0;
        if ply >= MAX_PLY - 1 {
            return self.eval_pos(pos, ply);
        }

        let in_check = pos.in_check();
        let mut best = -INF;

        if !in_check {
            let stand = self.eval_pos(pos, ply);
            if stand >= beta {
                return stand;
            }
            if stand > alpha {
                alpha = stand;
            }
            best = stand;
        }

        let mut list = MoveList::default();
        if in_check {
            generate(pos, &mut list);
        } else {
            generate_tactical(pos, &mut list);
        }

        let mut scores = [0i32; 256];
        for i in 0..list.len {
            let mv = list.moves[i];
            scores[i] = if mv.is_capture() {
                let see = crate::see::see(pos, mv);
                if see >= 0 {
                    1_000_000 + see.min(4000)
                } else {
                    -1_000_000 + see
                }
            } else if mv.is_promotion() {
                500_000
            } else {
                0
            };
        }

        let mut tried = 0;
        for i in 0..list.len {
            let mv = Self::pick_next(&mut list, &mut scores, i);
            if mv == self.excl[ply] {
                continue;
            }
            if !in_check && !is_capture_or_promo(mv) {
                continue;
            }
            // Skip captures that lose material, and hopeless captures.
            if !in_check && mv.is_capture() {
                if scores[i] < -500_000 && !mv.is_promotion() {
                    continue;
                }
                let victim = if mv.kind() == EN_PASSANT {
                    PAWN
                } else {
                    (pos.board[mv.to() as usize] as usize) % 6
                };
                if best + MVV[victim] + 200 < alpha {
                    continue;
                }
            }
            let mover = pos.side;
            let u = pos.make(mv);
            if pos.mover_in_check(mover) {
                pos.unmake(u);
                continue;
            }
            tried += 1;
            self.acc_push(ply, pos);
            self.sf_push(ply, pos);
            let score = if best == -INF {
                -self.qsearch(pos, -beta, -alpha, ply + 1)
            } else {
                let s = -self.qsearch(pos, -alpha - 1, -alpha, ply + 1);
                if s > alpha && s < beta {
                    -self.qsearch(pos, -beta, -alpha, ply + 1)
                } else {
                    s
                }
            };
            pos.unmake(u);
            if self.stop.load(Ordering::Relaxed) {
                return best.max(alpha);
            }
            if score > best {
                best = score;
                if score > alpha {
                    alpha = score;
                    self.pv_table[ply][0] = mv;
                    self.pv_len[ply] = 1;
                    if score >= beta {
                        return score;
                    }
                }
            }
        }
        if in_check && tried == 0 {
            return -MATE + ply as i32;
        }
        best
    }

    #[allow(clippy::too_many_arguments)]
    fn negamax(
        &mut self,
        pos: &mut Position,
        mut depth: i32,
        mut alpha: i32,
        mut beta: i32,
        ply: usize,
        after_null: bool,
        pv_node: bool,
    ) -> i32 {
        self.nodes += 1;
        if self.stop_requested() {
            return 0;
        }
        self.pv_len[ply] = 0;

        if ply >= MAX_PLY - 1 {
            return self.eval_pos(pos, ply);
        }

        let root = ply == 0;
        let in_check = pos.in_check();

        if !root {
            if pos.halfmove >= 100 || pos.is_draw_by_material() {
                return -self.tune.contempt;
            }
            if !after_null && pos.halfmove > 0 && self.is_repetition(pos.key, pos.halfmove) {
                return -self.tune.contempt;
            }
            // Mate distance pruning.
            let a = alpha.max(-MATE + ply as i32);
            let b = beta.min(MATE - ply as i32 - 1);
            if a >= b {
                return a;
            }
            alpha = a;
            beta = b;
        }

        if in_check {
            depth += 1;
        }
        if depth <= 0 {
            return self.qsearch(pos, alpha, beta, ply);
        }

        let mut tt_move = Move::NULL;
        let is_excluded = self.excl[ply] != Move::NULL;
        if let Some(d) = self.tt.probe(pos.key) {
            tt_move = d.mv;
            if is_excluded {
                tt_move = Move::NULL;
            }
            let tt_score = d.score;
            if !pv_node && !root && !is_excluded && d.depth >= depth {
                let score = if tt_score > MATE_THRESHOLD {
                    tt_score - ply as i32
                } else if tt_score < -MATE_THRESHOLD {
                    tt_score + ply as i32
                } else {
                    tt_score
                };
                match d.flag {
                    TT_EXACT => return score,
                    TT_LOWER if score >= beta => return score,
                    TT_UPPER if score <= alpha => return score,
                    _ => {}
                }
            }
        }

        // Singular extension: when the hash move beats every alternative by a
        // clear margin, it is extended. The probe re-searches this position
        // with the hash move excluded, at reduced depth.
        let mut extension = 0;
        if self.tune.se && !root && depth >= 8 && !in_check && !is_excluded && tt_move != Move::NULL {
            if let Some(d) = self.tt.probe(pos.key) {
                if d.depth >= depth - 3 {
                    let tt_score = if d.score > MATE_THRESHOLD {
                        d.score - ply as i32
                    } else if d.score < -MATE_THRESHOLD {
                        d.score + ply as i32
                    } else {
                        d.score
                    };
                    let singular = tt_score - 2 * depth;
                    let se_depth = ((depth - 1) / 2).max(1);
                    self.excl[ply] = tt_move;
                    let v = self.negamax(pos, se_depth, singular - 1, singular, ply, false, false);
                    self.excl[ply] = Move::NULL;
                    if v < singular {
                        extension = 1;
                    }
                }
            }
        }
        depth += extension;

        // Internal iterative reduction: with no hash move the move loop has to
        // guess, so search a ply shallower first and let that fill the table.
        if self.tune.iir && depth >= 4 && tt_move == Move::NULL && !in_check && pv_node {
            depth -= 1;
        }

        let static_eval = if in_check { -INF } else { self.eval_pos(pos, ply) };
        let in_check_now = in_check;
        self.static_stack[ply] = static_eval;
        // "Improving": the side to move is better off than on its previous turn.
        let improving = !in_check_now
            && ply >= 2
            && self.static_stack[ply] > self.static_stack[ply - 2]
            && self.static_stack[ply - 2] != -INF;

        // Reverse futility pruning.
        if !pv_node && !in_check && depth <= 6 {
            let margin = if improving {
                self.tune.rfp_imp * depth
            } else {
                self.tune.rfp * depth
            };
            if static_eval - margin >= beta {
                return static_eval - margin;
            }
        }

        // Razoring.
        if !pv_node && !in_check && depth <= 3 && static_eval + self.tune.razor * depth < alpha {
            let v = self.qsearch(pos, alpha, beta, ply);
            if v < alpha {
                return v;
            }
        }

        // Null move pruning.
        if !pv_node && !in_check && depth >= 3 && static_eval >= beta {
            let non_pawn = pos.by_type[KNIGHT] | pos.by_type[BISHOP] | pos.by_type[ROOK]
                | pos.by_type[QUEEN];
            if non_pawn & pos.by_color[pos.side as usize] != 0 {
                let r = self.tune.nmp_base + depth / self.tune.nmp_div;
                let old_ep = pos.ep;
                let old_key = pos.key;
                let z = crate::board::zobrist_for_null();
                pos.side ^= 1;
                pos.key ^= z.side;
                if old_ep != NO_SQ {
                    pos.key ^= z.ep[old_ep as usize];
                }
                pos.ep = NO_SQ;
                // A null move changes no features, but the child ply still needs a slot.
                self.sf_push(ply, pos);
                let score = -self.negamax(pos, depth - r, -beta, -beta + 1, ply + 1, true, false);
                pos.side ^= 1;
                pos.key = old_key;
                pos.ep = old_ep;
                if self.stop.load(Ordering::Relaxed) {
                    return 0;
                }
                if score >= beta {
                    return if score > MATE_THRESHOLD { beta } else { score };
                }
            }
        }

        self.key_stack.push(pos.key);
        let prev = self.prev_moves[ply];

        let mut list = MoveList::default();
        if in_check {
            generate(pos, &mut list);
        } else {
            generate(pos, &mut list);
        }
        let mut scores = [0i32; 256];
        self.order_moves(pos, &list, tt_move, ply.min(MAX_PLY - 2), prev, &mut scores);

        let mut best = -INF;
        let mut best_move = Move::NULL;
        let mut moves_searched = 0;
        let orig_alpha = alpha;

        for i in 0..list.len {
            let mv = Self::pick_next(&mut list, &mut scores, i);
            if mv == self.excl[ply] {
                continue;
            }
            let is_quiet = !is_capture_or_promo(mv);
            let gives_check;
            let moving_piece = pos.board[mv.from() as usize] as usize % 6;

            let mover = pos.side;
            let u = pos.make(mv);
            if pos.mover_in_check(mover) {
                pos.unmake(u);
                continue;
            }
            gives_check = pos.in_check();
            moves_searched += 1;
            if ply + 1 < MAX_PLY {
                self.prev_moves[ply + 1] = mv;
                self.prev_pieces[ply + 1] = moving_piece as u8;
            }

            let mut score;
            // Prune moves that cannot help before searching them.
            if !in_check && !pv_node && !gives_check {
                if is_quiet {
                    // Futility: far below alpha and too little depth left to recover.
                    if depth <= 2 && static_eval + self.tune.fut * depth <= alpha {
                        pos.unmake(u);
                        continue;
                    }
                    // Late move pruning: the nth quiet move is rarely the best one.
                    let limit = if improving {
                        self.tune.lmp_imp + depth * depth
                    } else {
                        self.tune.lmp + depth * depth / 2
                    };
                    if depth <= 5 && moves_searched as i32 > limit {
                        pos.unmake(u);
                        continue;
                    }
                } else if depth <= 3 && scores[i] < -1_000_000 {
                    // A capture whose exchange sequence loses material.
                    pos.unmake(u);
                    continue;
                }
            }

            self.acc_push(ply, pos);
            self.sf_push(ply, pos);
            if moves_searched == 1 {
                score = -self.negamax(pos, depth - 1, -beta, -alpha, ply + 1, false, pv_node);
            } else {
                let mut r = 0;
                if depth >= 3 && moves_searched > 3 && is_quiet && !gives_check {
                    let mv_i = (moves_searched.min(63)) as usize;
                    let d_i = (depth as usize).min(63);
                    r = self.lmr[d_i][mv_i];
                    if pv_node {
                        r -= 1;
                    }
                    if improving {
                        r -= 1;
                    }
                    if gives_check {
                        r -= 1;
                    }
                    if is_quiet {
                        // Moves with a good history score are searched deeper.
                        let hist = self.history[mover as usize][mv.from() as usize]
                            [mv.to() as usize];
                        r -= (hist / self.tune.hist_div).clamp(-2, 2);
                    }
                    r = r.clamp(0, (depth - 1).max(0));
                }
                score = -self.negamax(
                    pos,
                    depth - 1 - r,
                    -alpha - 1,
                    -alpha,
                    ply + 1,
                    false,
                    false,
                );
                if score > alpha && r > 0 {
                    score = -self.negamax(
                        pos,
                        depth - 1,
                        -alpha - 1,
                        -alpha,
                        ply + 1,
                        false,
                        false,
                    );
                }
                if score > alpha && pv_node {
                    score = -self.negamax(pos, depth - 1, -beta, -alpha, ply + 1, false, true);
                }
            }
            pos.unmake(u);

            if self.stop.load(Ordering::Relaxed) {
                self.key_stack.pop();
                return 0;
            }

            if score > best {
                best = score;
                best_move = mv;
                if score > alpha {
                    alpha = score;
                    if pv_node {
                        self.pv_table[ply][0] = mv;
                        let child = self.pv_len[ply + 1];
                        for k in 0..child {
                            self.pv_table[ply][k + 1] = self.pv_table[ply + 1][k];
                        }
                        self.pv_len[ply] = child + 1;
                    }
                    if score >= beta {
                        if is_quiet {
                            if self.killers[ply.min(MAX_PLY - 2)][0] != mv {
                                self.killers[ply.min(MAX_PLY - 2)][1] =
                                    self.killers[ply.min(MAX_PLY - 2)][0];
                                self.killers[ply.min(MAX_PLY - 2)][0] = mv;
                            }
                            let h = &mut self.history[pos.side as usize][mv.from() as usize]
                                [mv.to() as usize];
                            *h += depth * depth;
                            if prev != Move::NULL {
                                self.counter[prev.from() as usize][prev.to() as usize] = mv;
                                let ci = Self::cont_index(
                                    self.prev_pieces[ply],
                                    prev.to(),
                                    moving_piece,
                                    mv.to(),
                                );
                                let ch = &mut self.cont_hist[ci];
                                *ch += depth * depth;
                                *ch = (*ch).min(800_000);
                            }
                            if *h > 100_000 {
                                for from in 0..64 {
                                    for to in 0..64 {
                                        self.history[pos.side as usize][from][to] /= 2;
                                    }
                                }
                            }
                        }
                        break;
                    }
                }
            }
        }

        self.key_stack.pop();

        if moves_searched == 0 {
            return if in_check { -MATE + ply as i32 } else { 0 };
        }

        let flag = if best >= beta {
            TT_LOWER
        } else if best > orig_alpha {
            TT_EXACT
        } else {
            TT_UPPER
        };
        let store_score = if best > MATE_THRESHOLD {
            best + ply as i32
        } else if best < -MATE_THRESHOLD {
            best - ply as i32
        } else {
            best
        };
        if !is_excluded {
            self.tt.store(pos.key, best_move, store_score, depth, flag);
        }

        best
    }

    /// Run the search. The main thread drives the reported result; helper
    /// threads (Lazy SMP) search the same position and share the hash table.
    pub fn think(&mut self, pos: &mut Position, limits: &Limits) -> (Move, i32, i32) {
        self.stop.store(false, Ordering::Relaxed);
        self.tt.new_search();
        if self.threads <= 1 {
            return self.run(pos, limits);
        }
        let mut handles = Vec::new();
        for _ in 1..self.threads {
            let mut helper = self.helper();
            helper.verbose = false;
            let mut p = pos.clone();
            let lim = *limits;
            handles.push(thread::spawn(move || {
                helper.run(&mut p, &lim);
            }));
        }
        let result = self.run(pos, limits);
        self.stop.store(true, Ordering::Relaxed);
        for h in handles {
            h.join().ok();
        }
        result
    }

    fn helper(&self) -> Searcher {
        Searcher {
            tt: self.tt.clone(),
            threads: 1,
            tune: self.tune,
            sfnet_wanted: self.sfnet_wanted,
            sf_full: self.sf_full,
            sf_verify: self.sf_verify,
            killers: [[Move::NULL; 2]; MAX_PLY + 2],
            history: [[[0i32; 64]; 64]; 2],
            counter: [[Move::NULL; 64]; 64],
            prev_moves: [Move::NULL; MAX_PLY + 2],
            prev_pieces: [0; MAX_PLY + 2],
            cont_hist: Box::new([0; 6 * 64 * 6 * 64]),
            excl: [Move::NULL; MAX_PLY + 2],
            static_stack: [0; MAX_PLY + 2],
            lmr: self.lmr,
            nnue_on: self.nnue_on,
            blend: self.blend,
            sfnet: self.sfnet,
            sf_acc: self.sf_acc.clone(),
            sf_feat: self.sf_feat.clone(),
            acc: vec![0i32; (MAX_PLY + 2) * 2 * crate::nnue::HIDDEN],
            snap: vec![[0u8; 64]; MAX_PLY + 2],
            pv_table: [[Move::NULL; MAX_PLY]; MAX_PLY],
            pv_len: [0; MAX_PLY],
            root_pv: [Move::NULL; MAX_PLY],
            root_pv_len: 0,
            key_stack: self.key_stack.clone(),
            nodes: 0,
            stop: self.stop.clone(),
            start: Instant::now(),
            deadline: None,
            soft_deadline: None,
            max_nodes: None,
            max_depth: MAX_PLY as i32 - 2,
            best_move: Move::NULL,
            best_score: 0,
            completed_depth: 0,
            verbose: false,
            personality: Personality::default(),
            anticipate: Vec::new(),
            ant_matched: false,
            ant_stamp: 0,
        }
    }

    pub fn set_threads(&mut self, n: usize) {
        self.threads = n.clamp(1, 32);
    }

    /// Override the search margins from a `key=value,key=value` list, so a
    /// sweep can test them without a rebuild. Unknown keys are ignored.
    pub fn set_tune(&mut self, spec: &str) {
        let mut t = self.tune;
        for item in spec.split(',').filter(|s| !s.trim().is_empty()) {
            let (k, v) = match item.split_once('=') {
                Some(kv) => kv,
                None => continue,
            };
            let k = k.trim().to_ascii_lowercase();
            let iv = v.trim().parse::<i32>();
            let fv = v.trim().parse::<f32>();
            match (k.as_str(), iv, fv) {
                ("rfp_imp", Ok(n), _) => t.rfp_imp = n,
                ("rfp", Ok(n), _) => t.rfp = n,
                ("razor", Ok(n), _) => t.razor = n,
                ("fut", Ok(n), _) => t.fut = n,
                ("lmp_imp", Ok(n), _) => t.lmp_imp = n,
                ("lmp", Ok(n), _) => t.lmp = n,
                ("nmp_base", Ok(n), _) => t.nmp_base = n,
                ("nmp_div", Ok(n), _) => t.nmp_div = n.max(1),
                ("hist_div", Ok(n), _) => t.hist_div = n.max(1),
                ("iir", Ok(n), _) => t.iir = n != 0,
                ("se", Ok(n), _) => t.se = n != 0,
                ("contempt", Ok(n), _) => t.contempt = n,
                ("personality", Ok(n), _) => t.personality = n != 0,
                ("aggro_margin", Ok(n), _) => t.aggro_margin = n.max(0),
                ("pos_margin", Ok(n), _) => t.pos_margin = n.max(0),
                ("aggro_enter", Ok(n), _) => t.aggro_enter = n,
                ("aggro_exit", Ok(n), _) => t.aggro_exit = n,
                ("lmr_num", _, Ok(x)) => t.lmr_num = x,
                ("lmr_den", _, Ok(x)) => t.lmr_den = if x > 0.0 { x } else { t.lmr_den },
                (k, Ok(n), _) if k.starts_with("ev_") => {
                    t.eval.set_key(k, n);
                }
                _ => {}
            }
        }
        self.tune = t;
        self.lmr = t.lmr_table();
        self.sync_personality();
    }

    fn sync_personality(&mut self) {
        let t = self.tune;
        self.personality.enabled = t.personality;
        self.personality.aggro_margin = t.aggro_margin;
        self.personality.positional_margin = t.pos_margin;
        self.personality.enter = t.aggro_enter;
        self.personality.exit = t.aggro_exit;
    }

    /// Turn the adaptive personality on or off (UCI `Personality` option).
    pub fn set_personality(&mut self, on: bool) {
        self.tune.personality = on;
        self.sync_personality();
    }

    pub fn personality_enabled(&self) -> bool {
        self.tune.personality
    }

    /// Stop printing `info` lines (used by the data generator).
    pub fn set_silent(&mut self) {
        self.verbose = false;
    }

    /// Use the learned evaluation when a network file was found.
    pub fn set_nnue(&mut self, on: bool) {
        self.nnue_on = on;
    }

    /// Use the ported Stockfish network, when one was loaded.
    pub fn set_sfnet(&mut self, on: bool) {
        self.sfnet_wanted = on;
        self.sfnet = on && crate::sfnet::net().is_some();
    }

    /// Re-apply the requested evaluation after a net file has been loaded.
    pub fn reload_sfnet(&mut self) {
        self.sfnet = self.sfnet_wanted && crate::sfnet::net().is_some();
    }

    /// Combine both evaluations instead of replacing the hand-written one.
    pub fn set_blend(&mut self, on: bool) {
        self.blend = on;
    }

    fn acc_refresh(&mut self, pos: &Position) {
        if !self.nnue_on {
            return;
        }
        let net = match crate::nnue::net() {
            Some(n) => n,
            None => return,
        };
        let h = crate::nnue::HIDDEN;
        for p in 0..2 {
            net.refresh(&mut self.acc[p * h..p * h + h], p, &pos.board);
        }
        self.snap[0] = pos.board;
    }

    #[inline]
    /// Rebuild the Stockfish-net accumulator for the root position.
    fn sf_refresh(&mut self, pos: &Position) {
        let net = match crate::sfnet::net() {
            Some(n) if self.sfnet => n,
            _ => return,
        };
        // Slots are colour-indexed: a child must line up with its parent.
        for (slot, &p) in [0u8, 1].iter().enumerate() {
            self.sf_feat[0][slot] = net.feats(pos, p);
            let base = slot * crate::sfnet::HDL;
            net.refresh_acc(pos, p, &mut self.sf_acc[base..base + crate::sfnet::HDL]);
        }
    }

    /// Carry the accumulator one ply deeper, touching only changed features.
    fn sf_push(&mut self, ply: usize, pos: &Position) {
        let net = match crate::sfnet::net() {
            Some(n) if self.sfnet => n,
            _ => return,
        };
        if ply + 2 > MAX_PLY + 1 {
            return;
        }
        let hd = crate::sfnet::HDL;
        for slot in 0..2 {
            net.feats_into(pos, slot as u8, &mut self.sf_feat[ply + 1][slot]);
        }
        let next = (ply + 1) * 2 * hd;
        let (below, above) = self.sf_acc.split_at_mut(next);
        let prev_base = ply * 2 * hd;
        let feats = &self.sf_feat;
        for slot in 0..2 {
            let prev = &below[prev_base + slot * hd..prev_base + (slot + 1) * hd];
            let out = &mut above[slot * hd..(slot + 1) * hd];
            net.update_acc(&feats[ply][slot], &feats[ply + 1][slot], prev, out);
        }
    }

    fn acc_push(&mut self, ply: usize, pos: &Position) {
        if !self.nnue_on || ply + 2 >= MAX_PLY + 2 {
            return;
        }
        let net = match crate::nnue::net() {
            Some(n) => n,
            None => return,
        };
        let h = crate::nnue::HIDDEN;
        let stride = 2 * h;
        let before = self.snap[ply];
        let after = pos.board;
        {
            let (lo, hi) = self.acc.split_at_mut((ply + 1) * stride);
            let prev = &lo[ply * stride..ply * stride + stride];
            net.push(prev, &mut hi[..stride], &before, &after);
        }
        self.snap[ply + 1] = after;
    }

    #[inline]
    fn eval_pos(&self, pos: &Position, ply: usize) -> i32 {
        if self.sfnet {
            if let Some(net) = crate::sfnet::net() {
                let hd = crate::sfnet::HDL;
                let base = ply * 2 * hd;
                let full = self.sf_full;
                if !full && base + 2 * hd <= self.sf_acc.len() {
                    let stm = pos.side as usize;
                    let a0 = &self.sf_acc[base + stm * hd..base + (stm + 1) * hd];
                    let a1 = &self.sf_acc[base + (1 - stm) * hd..base + (2 - stm) * hd];
                    // Stockfish's internal unit is about 1/3 of a centipawn.
                    if self.sf_verify {
                        let mut f0 = [0i16; crate::sfnet::HDL];
                        let mut f1 = [0i16; crate::sfnet::HDL];
                        net.refresh_acc(pos, 0, &mut f0);
                        net.refresh_acc(pos, 1, &mut f1);
                        let c0 = &self.sf_acc[base..base + hd];
                        let c1 = &self.sf_acc[base + hd..base + 2 * hd];
                        if f0[..] != c0[..] || f1[..] != c1[..] {
                            let i = f0.iter().zip(a0.iter()).position(|(x, y)| x != y);
                            eprintln!(
                                "SFNET STALE ply {ply} stm {} diff {:?} root_feat0 {:?} cur_feat0 {:?}",
                                pos.side,
                                i.map(|k| (k, a0[k], f0[k])),
                                self.sf_feat[0][0].n_thr,
                                net.feats(pos, 0).n_thr
                            );
                            std::process::exit(9);
                        }
                    }
                    return net.forward(pos, [a0, a1]) * 100 / 300;
                }
                return net.eval(pos) * 100 / 300;
            }
        }
        if self.nnue_on {
            if let Some(net) = crate::nnue::net() {
                let h = crate::nnue::HIDDEN;
                let off = ply * 2 * h;
                let learned = net.eval(&self.acc[off..off + 2 * h], pos.side as usize);
                // Two estimates with different blind spots: averaging them
                // cancels part of each one's error.
                if self.blend {
                    return (learned + crate::eval::evaluate_with(pos, &self.tune.eval)) / 2;
                }
                return learned;
            }
        }
        crate::eval::evaluate_with(pos, &self.tune.eval)
    }
    pub fn set_hash(&mut self, mb: usize) {
        self.tt = Arc::new(TT::new(mb));
    }

    fn run(&mut self, pos: &mut Position, limits: &Limits) -> (Move, i32, i32) {
        self.nodes = 0;
        self.start = Instant::now();
        self.best_move = Move::NULL;
        self.best_score = 0;
        self.completed_depth = 0;
        self.max_nodes = limits.nodes;
        self.max_depth = limits.depth.unwrap_or(MAX_PLY as i32 - 2).min(MAX_PLY as i32 - 2);

        // Time allocation. soft_base is the target for this move; the
        // effective soft deadline is scaled after each iteration by how
        // settled the best move is (see below), and never exceeds hard_ms.
        self.deadline = None;
        self.soft_deadline = None;
        let mut soft_base_ms: Option<u64> = None;
        let mut hard_ms: Option<u64> = None;
        if let Some(mt) = limits.movetime {
            // Fixed time per move: aim to finish around half the budget when
            // the move is already clear, but never exceed the budget.
            let d = mt.saturating_sub(30).max(5);
            soft_base_ms = Some(d * 55 / 100);
            hard_ms = Some(d);
        } else {
            let (time, inc) = if pos.side == WHITE {
                (limits.wtime, limits.winc)
            } else {
                (limits.btime, limits.binc)
            };
            if let Some(t) = time {
                let inc = inc.unwrap_or(0);
                let reserved = 50u64;
                let safe = t.saturating_sub(reserved);
                let mtg = limits.movestogo.unwrap_or(30).max(1) as u64;
                let soft = (safe / mtg + inc * 3 / 4).max(5);
                let hard = (soft * 3).min(safe).max(5);
                soft_base_ms = Some(soft);
                hard_ms = Some(hard);
            }
        }
        if limits.infinite {
            soft_base_ms = None;
            hard_ms = None;
        }
        if let Some(sbm) = soft_base_ms {
            self.soft_deadline = Some(self.start + std::time::Duration::from_millis(sbm));
        }
        if let Some(h) = hard_ms {
            self.deadline = Some(self.start + std::time::Duration::from_millis(h));
        }

        if self.verbose {
            println!("info string catfish nodes start");
        }

        let mut prev_score = 0i32;
        self.prev_moves = [Move::NULL; MAX_PLY + 2];
        let mut root_moves = {
            let mut l = MoveList::default();
            generate(pos, &mut l);
            let mut v: Vec<(Move, i32)> = Vec::new();
            for &m in l.as_slice() {
                v.push((m, 0));
            }
            v
        };
        // Filter to legal moves.
        root_moves.retain(|(m, _)| {
            let us = pos.side;
            let u = pos.make(*m);
            let legal = !pos.mover_in_check(us);
            pos.unmake(u);
            legal
        });
        if root_moves.is_empty() {
            return (Move::NULL, 0, 0);
        }
        self.acc_refresh(pos);
        self.sf_refresh(pos);

        // Adaptive personality: re-evaluated once per search with hysteresis.
        self.personality.update(pos);
        // Anticipation: did the opponent play into one of the lines we hold?
        // Every stored continuation is verified against the exact board; a
        // move that is no longer legal invalidates that entry.
        let cur_sig = PosSig::of(pos);
        let legal_root: Vec<Move> = root_moves.iter().map(|(m, _)| *m).collect();
        self.anticipate.retain(|a| {
            a.sig != cur_sig
                || a.moves
                    .first()
                    .map_or(false, |m| legal_root.contains(m))
        });
        self.ant_matched = false;
        let mut ant_move: Option<Move> = None;
        if let Some(a) = self
            .anticipate
            .iter()
            .filter(|a| a.sig == cur_sig)
            .max_by_key(|a| (a.score, a.depth))
        {
            self.ant_matched = true;
            ant_move = a.moves.first().copied();
            if self.verbose {
                let mut line = String::new();
                for m in &a.moves {
                    line.push(' ');
                    line.push_str(&m.uci());
                }
                println!(
                    "info string continuation match score {} depth {} alternatives {} moves{}",
                    a.score,
                    a.depth,
                    self.anticipate.iter().filter(|b| b.sig == cur_sig).count(),
                    line
                );
            }
        }
        // When the game follows an anticipated line the saved time is not spent
        // less: it is redirected into re-searching alternatives to the expected
        // move at full strength. Only positions off every expected line give
        // the wider budget.
        let line_factor = if self.ant_matched {
            1.0
        } else if !self.anticipate.is_empty() {
            1.15
        } else {
            1.0
        };
        let complexity = position_complexity(pos, &root_moves);
        // Ordering prior from the personality for each root move.
        let mode = self.personality.mode;
        let mut priors: Vec<i32> = root_moves
            .iter()
            .map(|(m, _)| {
                if self.personality.enabled {
                    personality::move_prior(pos, *m, mode)
                } else {
                    0
                }
            })
            .collect();
        // Seed the root order from the expected continuation when it matches.
        if let Some(mv) = ant_move {
            if let Some(i) = root_moves.iter().position(|(m, _)| *m == mv) {
                root_moves.swap(0, i);
                priors.swap(0, i);
            }
        }

        let mut prev_iter_best = Move::NULL;
        let mut stable_iters: u32 = 0;

        for depth in 1..=self.max_depth {
            let asp = depth >= 4 && !self.stop.load(Ordering::Relaxed);
            let mut wa = if asp { prev_score - 20 } else { -INF };
            let mut wb = if asp { prev_score + 20 } else { INF };
            let mut iter_best;
            let mut iter_best_score;
            self.root_pv_len = 0;
            loop {
                let mut alpha = wa;
                let beta = wb;
                iter_best = Move::NULL;
                iter_best_score = -INF;
                let mut search_started = false;

                for idx in 0..root_moves.len() {
                    let mv = root_moves[idx].0;
                    // Root candidate pruning: once the gap to the current best
                    // is decisive, a move is dropped from the candidate list
                    // for the rest of this depth and not searched again.
                    if idx > 0 && search_started && depth >= 8 && alpha > -INF {
                        let gap = alpha - root_moves[idx].1;
                        // Keep forcing moves in the candidate list, and while
                        // search time remains keep every candidate alive.
                        let spare_time = self.deadline.is_some()
                            && self.soft_deadline.map_or(true, |s| Instant::now() < s);
                        if gap > 500 && !spare_time && priors[idx] < 30 {
                            root_moves[idx].1 = alpha - 600;
                            continue;
                        }
                    }
                    let us = pos.side;
                    let root_piece = pos.board[mv.from() as usize] as usize % 6;
                    let u = pos.make(mv);
                    self.prev_moves[1] = mv;
                    self.prev_pieces[1] = root_piece as u8;
                    if pos.mover_in_check(us) {
                        pos.unmake(u);
                        continue;
                    }
                    self.acc_push(0, pos);
                    self.sf_push(0, pos);
                    let score = if !search_started {
                        search_started = true;
                        -self.negamax(pos, depth - 1, -beta, -alpha, 1, false, true)
                    } else {
                        let mut s =
                            -self.negamax(pos, depth - 1, -alpha - 1, -alpha, 1, false, false);
                        if s > alpha && s < beta {
                            s = -self.negamax(pos, depth - 1, -beta, -alpha, 1, false, true);
                        }
                        s
                    };
                    pos.unmake(u);

                    if self.stop.load(Ordering::Relaxed) {
                        break;
                    }

                    root_moves[idx].1 = score;
                    if score > iter_best_score {
                        iter_best_score = score;
                        iter_best = mv;
                        if score > alpha {
                            alpha = score;
                            self.root_pv[0] = mv;
                            let child = self.pv_len[1];
                            for k in 0..child {
                                self.root_pv[k + 1] = self.pv_table[1][k];
                            }
                            self.root_pv_len = child + 1;
                        }
                    }
                }

                if self.stop.load(Ordering::Relaxed) || iter_best == Move::NULL {
                    break;
                }

                if asp && iter_best_score <= wa && wa > -INF {
                    wa = (iter_best_score - 60).max(-INF);
                    continue;
                }
                if asp && iter_best_score >= wb && wb < INF {
                    wb = (iter_best_score + 60).min(INF);
                    continue;
                }
                break;
            }

            if self.stop.load(Ordering::Relaxed) && iter_best == Move::NULL {
                break;
            }
            if iter_best == Move::NULL {
                break;
            }

            self.best_move = iter_best;
            self.best_score = iter_best_score;
            self.completed_depth = depth;
            prev_score = iter_best_score;

            // Print info.
            let elapsed = self.start.elapsed().as_millis().max(1) as u64;
            let nps = self.nodes * 1000 / elapsed;
            let mut pv_s = String::new();
            let plen = self.root_pv_len;
            if plen > 0 {
                for k in 0..plen {
                    if self.root_pv[k] == Move::NULL {
                        break;
                    }
                    pv_s.push(' ');
                    pv_s.push_str(&self.root_pv[k].uci());
                }
            } else {
                pv_s.push(' ');
                pv_s.push_str(&iter_best.uci());
            }
            if self.verbose {
                println!(
                    "info depth {} score {} nodes {} nps {} time {} hashfull {} pv{}",
                    depth,
                    score_string(iter_best_score),
                    self.nodes,
                    nps,
                    elapsed,
                    self.tt.hashfull(),
                    pv_s
                );
            }

            // Sort root moves by score plus the personality ordering prior.
            {
                let mut zipped: Vec<(Move, i32, i32)> = root_moves
                    .iter()
                    .zip(priors.iter())
                    .map(|(&(m, sc), &p)| (m, sc, p))
                    .collect();
                zipped.sort_by(|a, b| {
                    (b.1 + b.2)
                        .cmp(&(a.1 + a.2))
                        .then(b.1.cmp(&a.1))
                });
                for (k, (m, sc, p)) in zipped.into_iter().enumerate() {
                    root_moves[k] = (m, sc);
                    priors[k] = p;
                }
            }

            if iter_best == prev_iter_best {
                stable_iters += 1;
            } else {
                stable_iters = 0;
            }
            prev_iter_best = iter_best;

            let gap2 = if root_moves.len() > 1 {
                iter_best_score - root_moves[1].1
            } else {
                10_000
            };
            let easy = stable_iters >= 3
                && depth >= 8
                && gap2 >= 150
                && iter_best_score.abs() <= MATE_THRESHOLD;
            let decided_endgame = iter_best_score.abs() >= 600 && non_pawn_pieces(pos) <= 6;

            // Spend less time when the move is settled: the best move has not
            // changed for several iterations (or is clearly better), or the
            // position is a decided endgame.
            if let (Some(sbm), Some(h)) = (soft_base_ms, hard_ms) {
                let scale = if easy || decided_endgame {
                    0.45
                } else if stable_iters >= 3 {
                    0.7
                } else if stable_iters == 2 {
                    0.9
                } else if stable_iters == 1 {
                    1.15
                } else if gap2 < 25 {
                    // Unsettled, close call: spend up to the hard limit.
                    1.7
                } else {
                    1.4
                };
                let scaled = (sbm as f64 * scale * complexity * line_factor) as u64;
                let soft = scaled.clamp(5, h);
                self.soft_deadline = Some(self.start + std::time::Duration::from_millis(soft));
            }

            if self.stop.load(Ordering::Relaxed) {
                break;
            }
            if self.max_nodes.is_none() && self.nodes > 0 && self.soft_time_up() {
                break;
            }
            if iter_best_score.abs() > MATE_THRESHOLD {
                break;
            }
        }

        // Among near-equal root moves, favour initiative (aggressive mode) or
        // development and safety (positional mode); verified by an exact search.
        self.apply_personality_choice(pos, &mut root_moves, &priors);

        // Score the runner-up moves so their win percentages are real
        // search scores, not just bounds from the PVS null-window searches.
        let cand_budget = match self.deadline {
            Some(dl) => {
                Instant::now() + std::time::Duration::from_millis(25) < dl
            }
            None => !limits.infinite,
        };
        if self.verbose
            && cand_budget
            && limits.nodes.is_none()
            && root_moves.len() > 1
            && self.completed_depth >= 2
        {
            let depth = self.completed_depth;
            let best_sc = self.best_score;
            let mut line = format!(
                "info string candidates {} {:.1}%",
                self.best_move.uci(),
                win_pct(best_sc)
            );
            let mut shown = 1usize;
            self.stop.store(false, Ordering::Relaxed);
            // Bound the runner-up pass to a slice of the time already spent
            // and of the time left, so the candidate list never delays the move.
            let spent = self.start.elapsed().as_millis() as u64;
            let left = match self.deadline {
                Some(dl) => dl.saturating_duration_since(Instant::now()).as_millis() as u64,
                None => 400,
            };
            let extra_ms = (spent / 3).min(left / 2).clamp(20, 400);
            self.soft_deadline =
                Some(Instant::now() + std::time::Duration::from_millis(extra_ms));
            for k in 1..root_moves.len() {
                if shown >= 5 || self.stop.load(Ordering::Relaxed) {
                    break;
                }
                let mv = root_moves[k].0;
                if mv == self.best_move {
                    continue;
                }
                let us = pos.side;
                let root_piece = pos.board[mv.from() as usize] as usize % 6;
                let u = pos.make(mv);
                self.prev_moves[1] = mv;
                self.prev_pieces[1] = root_piece as u8;
                if pos.mover_in_check(us) {
                    pos.unmake(u);
                    continue;
                }
                self.acc_push(0, pos);
                self.sf_push(0, pos);
                let mut s =
                    -self.negamax(pos, depth - 1, -best_sc - 1, -best_sc + 100, 1, false, false);
                if s > best_sc && !self.stop.load(Ordering::Relaxed) {
                    s = -self.negamax(pos, depth - 1, -INF, -best_sc, 1, false, true);
                }
                pos.unmake(u);
                if self.stop.load(Ordering::Relaxed) {
                    break;
                }
                if s <= best_sc - 100 {
                    line.push_str(&format!(" {} <={:.1}%", mv.uci(), win_pct(s)));
                } else {
                    line.push_str(&format!(" {} {:.1}%", mv.uci(), win_pct(s)));
                }
                shown += 1;
            }
            println!("{}", line);
        }

        self.build_anticipation(pos);
        (self.best_move, self.best_score, self.completed_depth)
    }

    /// Record (and merge) the expected continuations from this search's PV at
    /// every our-turn position, so the next search can reuse them when the game
    /// follows the line, while checking the actual position for better moves.
    fn build_anticipation(&mut self, pos: &Position) {
        if self.completed_depth < 4 || self.root_pv_len < 3 {
            return;
        }
        let plies = self.root_pv_len.min(MAX_PLY - 2);
        let mut p = pos.clone();
        let mut ancestors: Vec<u64> = Vec::new();
        let mut chain: Vec<Anticipated> = Vec::new();
        for i in 0..plies {
            if i % 2 == 0 && self.root_pv[i] != Move::NULL {
                let mut tail: Vec<Move> = Vec::new();
                for k in i..plies {
                    if self.root_pv[k] == Move::NULL {
                        break;
                    }
                    tail.push(self.root_pv[k]);
                }
                if !tail.is_empty() {
                    let (score, depth) = if i == 0 {
                        (self.best_score, self.completed_depth)
                    } else if let Some(t) = self.tt.probe(p.key) {
                        let need = (self.completed_depth - i as i32).max(0);
                        if t.flag == crate::tt::TT_EXACT && t.depth >= need {
                            (t.score, t.depth)
                        } else {
                            (self.best_score, need)
                        }
                    } else {
                        (self.best_score, (self.completed_depth - i as i32).max(0))
                    };
                    let sig = PosSig::of(&p);
                    chain.push(Anticipated {
                        sig,
                        moves: tail,
                        score,
                        depth,
                        ancestors: ancestors.clone(),
                        stamp: 0,
                    });
                    ancestors.push(sig.key);
                }
            }
            let mv = self.root_pv[i];
            if mv == Move::NULL {
                break;
            }
            let us = p.side;
            let u = p.make(mv);
            if p.mover_in_check(us) {
                break;
            }
            let _ = u;
        }
        self.ant_stamp += 1;
        let log = merge_continuations(&mut self.anticipate, chain, self.ant_stamp);
        if self.verbose {
            for (sig, old_mv, new_mv, old_score, new_score) in log {
                println!(
                    "info string continuation replaced key {:016x} {} score {} -> {} score {}",
                    sig.key,
                    old_mv.uci(),
                    old_score,
                    new_mv.uci(),
                    new_score
                );
            }
        }
    }

    /// Drop all stored continuations (new game / hash clear).
    pub fn clear_continuations(&mut self) {
        self.anticipate.clear();
        self.ant_matched = false;
    }

    /// Near-equal root tie-break by the personality, verified with an exact search.
    fn apply_personality_choice(
        &mut self,
        pos: &mut Position,
        root_moves: &mut Vec<(Move, i32)>,
        priors: &[i32],
    ) {
        if !self.personality.enabled
            || root_moves.len() < 2
            || self.completed_depth < 2
            || self.best_score.abs() > MATE_THRESHOLD
        {
            return;
        }
        let margin = self.personality.margin();
        if margin <= 0 {
            return;
        }
        let best_sc = self.best_score;
        let best_prior = root_moves
            .iter()
            .position(|(m, _)| *m == self.best_move)
            .map(|i| priors[i])
            .unwrap_or(0);
        let mut cand: Option<(usize, i32)> = None;
        for k in 0..root_moves.len() {
            let (mv, sc) = root_moves[k];
            if mv == self.best_move || sc < best_sc - margin || sc.abs() > MATE_THRESHOLD {
                continue;
            }
            let pr = priors[k];
            if pr <= best_prior || pr <= 0 {
                continue;
            }
            if cand.map_or(true, |(_, cp)| pr > cp) {
                cand = Some((k, pr));
            }
        }
        let (k, _) = match cand {
            Some(c) => c,
            None => return,
        };
        if let Some(dl) = self.deadline {
            if Instant::now() + std::time::Duration::from_millis(10) >= dl {
                return;
            }
        }
        let mv = root_moves[k].0;
        let depth = self.completed_depth;
        let root_piece = pos.board[mv.from() as usize] as usize % 6;
        let u = pos.make(mv);
        self.prev_moves[1] = mv;
        self.prev_pieces[1] = root_piece as u8;
        self.acc_push(0, pos);
        self.sf_push(0, pos);
        let s = -self.negamax(pos, depth - 1, -INF, INF, 1, false, true);
        if self.stop.load(Ordering::Relaxed) {
            pos.unmake(u);
            return;
        }
        let child = self.pv_len[1];
        pos.unmake(u);
        if s >= best_sc - margin {
            self.best_move = mv;
            if s > best_sc {
                self.best_score = s;
            }
            self.root_pv[0] = mv;
            for j in 0..child.min(MAX_PLY - 2) {
                self.root_pv[j + 1] = self.pv_table[1][j];
            }
            self.root_pv_len = (child + 1).min(MAX_PLY);
        }
    }
}

/// Position complexity factor for time allocation: tactical tension and checks
/// get more time, a sparse endgame gets less.
fn position_complexity(pos: &Position, root_moves: &[(Move, i32)]) -> f64 {
    let mut caps = 0;
    let mut checks = 0;
    let mut tmp = pos.clone();
    for &(mv, _) in root_moves {
        if mv.is_capture() {
            caps += 1;
        }
        let us = tmp.side;
        let u = tmp.make(mv);
        if !tmp.mover_in_check(us) && tmp.in_check() {
            checks += 1;
        }
        tmp.unmake(u);
    }
    let n = non_pawn_pieces(pos);
    let mut f: f64 = 1.0;
    if pos.in_check() {
        f += 0.2;
    }
    if checks >= 1 {
        f += 0.1;
    }
    if caps >= 3 {
        f += 0.1;
    }
    if pos.by_type[QUEEN] == 0 {
        f -= 0.1;
    }
    if n <= 6 {
        f -= 0.15;
    }
    f.clamp(0.75, 1.3)
}

/// Win probability (percent, 0..100) for the side to move from a centipawn
/// score, using the standard logistic mapping. Mate scores map to 0 or 100.
fn win_pct(score: i32) -> f64 {
    if score > MATE_THRESHOLD {
        100.0
    } else if score < -MATE_THRESHOLD {
        0.0
    } else {
        100.0 / (1.0 + (-0.00368208 * score as f64).exp())
    }
}

/// Number of non-pawn pieces (knights, bishops, rooks, queens) on the board.
fn non_pawn_pieces(pos: &Position) -> u32 {
    let mut n = 0;
    for t in 1..5 {
        n += pos.by_type[t].count_ones();
    }
    n
}

fn score_string(score: i32) -> String {
    if score > MATE_THRESHOLD {
        let plies = MATE - score;
        format!("mate {}", (plies + 1) / 2)
    } else if score < -MATE_THRESHOLD {
        let plies = MATE + score;
        format!("mate -{}", (plies + 1) / 2)
    } else {
        format!("cp {}", score)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn win_pct_is_monotonic_and_bounded() {
        assert!((win_pct(0) - 50.0).abs() < 1e-9);
        assert!(win_pct(100) > 58.0 && win_pct(100) < 60.0);
        assert!(win_pct(-100) > 40.0 && win_pct(-100) < 42.0);
        assert_eq!(win_pct(MATE + 10), 100.0);
        assert_eq!(win_pct(-MATE - 10), 0.0);
    }

    #[test]
    fn non_pawn_pieces_counts_startpos() {
        let pos = Position::startpos();
        assert_eq!(non_pawn_pieces(&pos), 14);
    }

    fn legal_moves(pos: &Position) -> Vec<Move> {
        let mut l = crate::movegen::MoveList::default();
        crate::movegen::generate(pos, &mut l);
        l.as_slice().to_vec()
    }

    #[test]
    fn continuation_sig_tracks_board_side_and_rights() {
        let pos = Position::startpos();
        let sig = PosSig::of(&pos);
        assert_eq!(sig, PosSig::of(&pos));
        let mut p2 = pos.clone();
        let mv = legal_moves(&pos)[0];
        p2.make(mv);
        assert_ne!(sig, PosSig::of(&p2));
        // Same pieces and side but a different en passant square is different.
        let mut p3 = pos.clone();
        p3.ep = 0;
        assert_ne!(sig, PosSig::of(&p3));
        p3 = pos.clone();
        p3.castling ^= 1;
        assert_ne!(sig, PosSig::of(&p3));
        p3 = pos.clone();
        p3.side ^= 1;
        assert_ne!(sig, PosSig::of(&p3));
    }

    #[test]
    fn continuation_merge_keeps_alternatives_and_invalidates_descendants() {
        let pos = Position::startpos();
        let sig = PosSig::of(&pos);
        let ms = legal_moves(&pos);
        let mut p2 = pos.clone();
        p2.make(ms[0]);
        let sig2 = PosSig::of(&p2);
        let mut store = Vec::new();
        let mk = |sig: PosSig, mv: Move, score: i32, depth: i32, anc: Vec<u64>| Anticipated {
            sig,
            moves: vec![mv],
            score,
            depth,
            ancestors: anc,
            stamp: 0,
        };
        let chain = vec![
            mk(sig, ms[0], 20, 10, vec![]),
            mk(sig2, ms[1], -5, 8, vec![sig.key]),
        ];
        let log = merge_continuations(&mut store, chain, 1);
        assert!(log.is_empty());
        assert_eq!(store.len(), 2);

        // Same position, clearly better alternative at equal depth: replaces the
        // old move and drops its descendant branch.
        let chain = vec![mk(sig, ms[2], 80, 10, vec![])];
        let log = merge_continuations(&mut store, chain, 2);
        assert_eq!(log.len(), 1);
        assert!(store.iter().all(|a| a.sig == sig && a.moves[0] == ms[2]));

        // Deeper but worse in evaluation does not replace the old continuation.
        let chain = vec![mk(sig, ms[4], 30, 14, vec![])];
        let log = merge_continuations(&mut store, chain, 3);
        assert!(log.is_empty());
        assert!(store.iter().any(|a| a.moves[0] == ms[2] && a.score == 80));

        // Marginally better alternative is kept alongside, not over the best.
        let chain = vec![mk(sig, ms[3], 85, 10, vec![])];
        let log = merge_continuations(&mut store, chain, 3);
        assert!(log.is_empty());
        assert_eq!(store.iter().filter(|a| a.sig == sig).count(), 2);
        assert!(store.iter().any(|a| a.moves[0] == ms[2] && a.score == 80));
    }
}
