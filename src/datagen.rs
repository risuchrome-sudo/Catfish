//! Training data generator.
//!
//! Plays self-play games at a fixed search depth and records every quiet
//! position together with the score the search returned for it. The learned
//! evaluation is fitted to those scores, so the data replaces the hand-written
//! piece-square tables with something measured from the engine's own search.

use crate::board::*;
use crate::movegen::*;
use crate::search::{Limits, Searcher};
use crate::types::*;
use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Seek, SeekFrom, Write};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;

const MAX_GAME_PLIES: usize = 260;
const SKIP_SCORE: i32 = 2500;

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Rng {
        Rng(seed | 1)
    }
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn below(&mut self, n: usize) -> usize {
        if n == 0 {
            0
        } else {
            (self.next() % n as u64) as usize
        }
    }
}

/// Seed for one (thread, game) pair: a restarted run replays the same games a
/// fresh run would, so progress recorded after each game is exact.
fn game_seed(t: usize, g: usize) -> u64 {
    let mut x = 0x9E37_79B9_7F4A_7C15u64 ^ (t as u64 + 1).wrapping_mul(0x1000_0001);
    x ^= (g as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    x ^= x >> 33;
    x = x.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
    x ^ (x >> 33) | 1
}

/// Offset just past the last complete line of `path` (0 if it does not exist
/// or has no newline). Anything after it is a truncated write from a kill.
fn complete_len(path: &str) -> u64 {
    let blob = match std::fs::read(path) {
        Ok(b) => b,
        Err(_) => return 0,
    };
    match blob.iter().rposition(|b| *b == b'\n') {
        Some(i) => i as u64 + 1,
        None => 0,
    }
}

/// Completed games and byte offset for one thread, from `<path>.progress`.
/// Without a progress file, an existing position file is adopted as-is rather
/// than thrown away: its complete lines stay, new games are appended.
fn resume_state(path: &str) -> (usize, u64) {
    let prog = format!("{}.progress", path);
    match std::fs::read_to_string(&prog) {
        Ok(text) => {
            let mut it = text.split_whitespace();
            let games = it.next().and_then(|s| s.parse().ok()).unwrap_or(0);
            let offset: u64 = it.next().and_then(|s| s.parse().ok()).unwrap_or(0);
            (games, offset.min(complete_len(path)))
        }
        Err(_) => (0, complete_len(path)),
    }
}

/// Records progress after a completed game so a kill loses at most one game.
fn save_state(path: &str, games: usize, len: u64) {
    let prog = format!("{}.progress", path);
    let tmp = format!("{}.progress.tmp", path);
    if std::fs::write(&tmp, format!("{} {}\n", games, len)).is_ok() {
        let _ = std::fs::rename(&tmp, &prog);
    }
}

fn board_line(pos: &Position) -> [u8; 64] {
    let mut out = [b'.'; 64];
    for sq in 0..64 {
        let p = pos.board[sq];
        if p != EMPTY {
            out[sq] = PIECE_CHARS[p as usize];
        }
    }
    out
}

fn legal(pos: &Position) -> MoveList {
    let mut list = MoveList::default();
    generate(pos, &mut list);
    list
}

fn replay(pos: &mut Position, mv: Move) -> bool {
    pos.make_legal(mv).is_some()
}

/// One self-play game. Returns the number of positions written.
fn play_game(
    searcher: &mut Searcher,
    rng: &mut Rng,
    out: &mut BufWriter<File>,
    depth: i32,
) -> usize {
    let mut pos = Position::startpos();
    let mut keys: Vec<u64> = Vec::with_capacity(MAX_GAME_PLIES);
    let mut written = 0usize;

    // Random opening so games spread out instead of all transposing early.
    let opening = 2 + rng.below(4);
    for _ in 0..opening {
        let list = legal(&pos);
        if list.len == 0 {
            return 0;
        }
        let mv = list.moves[rng.below(list.len)];
        if !replay(&mut pos, mv) {
            return 0;
        }
    }

    for _ply in 0..MAX_GAME_PLIES {
        let list = legal(&pos);
        if list.len == 0 {
            break;
        }
        if pos.halfmove >= 100 || pos.is_draw_by_material() {
            break;
        }
        let mut reps = 0;
        for k in &keys {
            if *k == pos.key {
                reps += 1;
            }
        }
        if reps >= 1 {
            break;
        }

        let limits = Limits {
            depth: Some(depth),
            movetime: None,
            nodes: None,
            wtime: None,
            btime: None,
            winc: None,
            binc: None,
            movestogo: None,
            infinite: false,
        };
        let (best, score, _d) = searcher.think(&mut pos, &limits);

        // Quiet positions only: the learned eval never sees a check, and a
        // mate-score position teaches nothing about positional values.
        if !pos.in_check() && score.abs() < SKIP_SCORE {
            let line = board_line(&pos);
            let _ = out.write_all(&line);
            let _ = out.write_all(if pos.side == WHITE { b" w " } else { b" b " });
            let _ = writeln!(out, "{}", score);
            written += 1;
        }

        keys.push(pos.key);

        // Mostly the searched move, sometimes a random legal one: the recorded
        // score belongs to the position, so this only adds variety.
        let play = if rng.below(100) < 4 {
            list.moves[rng.below(list.len)]
        } else if best != Move::NULL {
            best
        } else {
            break;
        };
        if !replay(&mut pos, play) {
            break;
        }
    }
    let _ = out.flush();
    written
}

/// `catfish datagen <games> <depth> <out_prefix> <threads>`
pub fn run(args: &[String]) {
    let games: usize = args.first().and_then(|s| s.parse().ok()).unwrap_or(1000);
    let depth: i32 = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(8);
    let prefix = args
        .get(2)
        .cloned()
        .unwrap_or_else(|| "data/pos".to_string());
    let threads: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(1);

    let stop = Arc::new(AtomicBool::new(false));
    let per_thread = (games / threads.max(1)).max(1);
    let mut handles = Vec::new();

    for t in 0..threads {
        let stop = stop.clone();
        let prefix = prefix.clone();
        handles.push(thread::spawn(move || {
            let mut searcher = Searcher::new(16);
            searcher.set_silent();
            let path = format!("{}.{}.txt", prefix, t);
            let (start_game, mut len) = resume_state(&path);
            let mut file = match OpenOptions::new().create(true).write(true).open(&path) {
                Ok(f) => f,
                Err(e) => {
                    eprintln!("datagen: cannot open {}: {}", path, e);
                    return 0;
                }
            };
            // Drop any half-written game, then append from the resume offset.
            if file.set_len(len).is_err() || file.seek(SeekFrom::Start(len)).is_err() {
                eprintln!("datagen: cannot position {} at {}", path, len);
                return 0;
            }
            if start_game > 0 || len > 0 {
                eprintln!(
                    "datagen: thread {} resuming at game {} ({} bytes kept)",
                    t, start_game, len
                );
            }
            let mut out = BufWriter::with_capacity(1 << 20, file);
            let mut total = 0usize;
            for g in start_game..per_thread {
                if stop.load(Ordering::Relaxed) {
                    break;
                }
                let mut rng = Rng::new(game_seed(t, g));
                total += play_game(&mut searcher, &mut rng, &mut out, depth);
                let _ = out.flush();
                len = out.get_ref().metadata().map(|m| m.len()).unwrap_or(len);
                save_state(&path, g + 1, len);
                if t == 0 && g % 50 == 49 {
                    eprintln!("datagen: thread 0 {} games", g + 1);
                }
            }
            let _ = out.flush();
            eprintln!("datagen: thread {} wrote {} positions to {}", t, total, path);
            total
        }));
    }

    let mut total = 0usize;
    for h in handles {
        total += h.join().unwrap_or(0);
    }
    println!(
        "datagen: {} positions in {} games at depth {}",
        total, games, depth
    );
}
