use crate::bitboard::init;
use crate::board::*;
use crate::movegen::{generate, perft, MoveList};
use crate::search::{Limits, Searcher, MAX_PLY};
use crate::types::*;
use std::io::{self, BufRead, Write};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, Sender};
use std::sync::Arc;
use std::thread;

pub const ENGINE_NAME: &str = "Catfish";
pub const ENGINE_AUTHOR: &str = "Catfish project";
pub const ENGINE_VERSION: &str = "0.1.0";

enum Cmd {
    Go {
        pos: Position,
        keys: Vec<u64>,
        limits: Limits,
        ponder: bool,
    },
    SetHash(usize),
    SetThreads(usize),
    SetEval(bool),
    SetBlend(bool),
    SetSfNet(bool),
    LoadSfNet(String),
    LoadNnue(String),
    SetTune(String),
    SetBook(bool),
    SetPersonality(bool),
    SetPonder,
    LoadBook(String),
    ClearHash,
    Quit,
}

pub struct Uci {
    pos: Position,
    history: Vec<u64>,
    hash_mb: usize,
    stop: Arc<AtomicBool>,
    ponder_release: Arc<AtomicBool>,
    ponder_on: Arc<AtomicBool>,
    tx: Sender<Cmd>,
    worker: Option<thread::JoinHandle<()>>,
}

impl Uci {
    pub fn new() -> Uci {
        init();
        let stop = Arc::new(AtomicBool::new(false));
        let ponder_release = Arc::new(AtomicBool::new(true));
        let (tx, rx) = channel::<Cmd>();
        let stop_flag = stop.clone();
        let release_flag = ponder_release.clone();
        let worker = thread::spawn(move || {
            let mut searcher = Searcher::new(64);
            searcher.stop = stop_flag;
            let mut book = crate::book::EMBEDDED_BOOK.to_vec();
            let mut book_on = true;
            while let Ok(cmd) = rx.recv() {
                match cmd {
                    Cmd::Go {
                        mut pos,
                        keys,
                        limits,
                        ponder,
                    } => {
                        let timed = limits.depth.is_none()
                            && limits.nodes.is_none()
                            && !limits.infinite;
                        if book_on && timed && !ponder {
                            let pick = if searcher.personality_enabled() {
                                crate::book::probe_positional_rand(&pos, &book)
                            } else {
                                crate::book::probe(&pos, &book)
                            };
                            if let Some(mv) = pick {
                                println!("info string book move {}", mv.uci());
                                println!("bestmove {}", mv.uci());
                                io::stdout().flush().ok();
                                continue;
                            }
                        }
                        searcher.set_history(keys);
                        searcher.max_depth = MAX_PLY as i32 - 2;
                        let (mv, _score, _depth) = searcher.think(&mut pos, &limits);
                        // While pondering, hold the move until ponderhit or stop.
                        if ponder {
                            while !release_flag.load(Ordering::Relaxed) {
                                thread::sleep(std::time::Duration::from_micros(200));
                            }
                        }
                        if mv == Move::NULL {
                            println!("bestmove 0000");
                        } else {
                            println!("bestmove {}", mv.uci());
                        }
                        io::stdout().flush().ok();
                    }
                    Cmd::SetHash(mb) => searcher.set_hash(mb),
                    Cmd::SetThreads(n) => searcher.set_threads(n),
                    Cmd::SetEval(on) => searcher.set_nnue(on),
                    Cmd::SetBlend(on) => searcher.set_blend(on),
                    Cmd::SetSfNet(on) => searcher.set_sfnet(on),
                    Cmd::LoadSfNet(path) => {
                        let loaded = crate::sfnet::load_file(&path).is_ok();
                        if !loaded {
                            println!("info string failed to load SF net {path}");
                        }
                        searcher.reload_sfnet();
                    }
                    Cmd::LoadNnue(path) => {
                        if let Err(e) = crate::nnue::load_file(&path) {
                            println!("info string {e}");
                        }
                    }
                    Cmd::SetTune(s) => searcher.set_tune(&s),
                    Cmd::SetBook(on) => book_on = on,
                    Cmd::SetPersonality(on) => searcher.set_personality(on),
                    Cmd::SetPonder => {}
                    Cmd::LoadBook(path) => book = crate::book::load(&path),
                    Cmd::ClearHash => {
                        searcher.tt.clear();
                        searcher.clear_continuations();
                    }
                    Cmd::Quit => break,
                }
            }
        });
        Uci {
            pos: Position::startpos(),
            history: Vec::new(),
            hash_mb: 64,
            stop,
            ponder_release,
            ponder_on: Arc::new(AtomicBool::new(false)),
            tx,
            worker: Some(worker),
        }
    }

    pub fn run(&mut self) {
        let stdin = io::stdin();
        for line in stdin.lock().lines() {
            let line = match line {
                Ok(l) => l,
                Err(_) => break,
            };
            let line = line.trim().to_string();
            if line.is_empty() {
                continue;
            }
            if !self.handle(&line) {
                break;
            }
        }
        let _ = self.tx.send(Cmd::Quit);
        if let Some(h) = self.worker.take() {
            h.join().ok();
        }
    }

    fn handle(&mut self, line: &str) -> bool {
        let parts: Vec<&str> = line.split_whitespace().collect();
        match parts[0] {
            "uci" => {
                println!("id name {} {}", ENGINE_NAME, ENGINE_VERSION);
                println!("id author {}", ENGINE_AUTHOR);
                println!("option name Hash type spin default 64 min 1 max 4096");
                println!("option name Threads type spin default 1 min 1 max 32");
                println!("option name EvalType type combo default Hand var NNUE var Blend var SFNet var Hand");
                println!("option name SfNetFile type string default nets/sf.nnue");
                println!("option name NnueFile type string default ");
                println!("option name Book type check default true");
                println!("option name BookFile type string default ");
                println!("option name Personality type check default true");
                println!("option name Ponder type check default false");
                println!("option name Tune type string default ");
                println!("option name Clear Hash type button");
                println!("uciok");
            }
            "isready" => println!("readyok"),
            "ucinewgame" => {
                self.pos = Position::startpos();
                self.history.clear();
                let _ = self.tx.send(Cmd::ClearHash);
            }
            "setoption" => {
                let mut name: Option<String> = None;
                let mut value: Option<String> = None;
                let mut i = 1;
                while i < parts.len() {
                    match parts[i] {
                        "name" => {
                            let mut n = String::new();
                            i += 1;
                            while i < parts.len() && parts[i] != "value" {
                                if !n.is_empty() {
                                    n.push(' ');
                                }
                                n.push_str(parts[i]);
                                i += 1;
                            }
                            name = Some(n);
                            continue;
                        }
                        "value" => {
                            let mut v = String::new();
                            i += 1;
                            while i < parts.len() {
                                if !v.is_empty() {
                                    v.push(' ');
                                }
                                v.push_str(parts[i]);
                                i += 1;
                            }
                            value = Some(v);
                            continue;
                        }
                        _ => i += 1,
                    }
                }
                if let Some(n) = name {
                    if n.eq_ignore_ascii_case("Hash") {
                        if let Some(mb) = value.as_ref().and_then(|v| v.parse::<usize>().ok()) {
                            self.hash_mb = mb.clamp(1, 4096);
                            let _ = self.tx.send(Cmd::SetHash(self.hash_mb));
                        }
                    } else if n.eq_ignore_ascii_case("Threads") {
                        if let Some(t) = value.as_ref().and_then(|v| v.parse::<usize>().ok()) {
                            let _ = self.tx.send(Cmd::SetThreads(t));
                        }
                    } else if n.eq_ignore_ascii_case("EvalType") {
                        let mode = value.clone().unwrap_or_default();
                        let sfnet = mode.eq_ignore_ascii_case("SFNet");
                        let on = !mode.eq_ignore_ascii_case("Hand") && !sfnet;
                        let _ = self.tx.send(Cmd::SetEval(on));
                        let _ = self
                            .tx
                            .send(Cmd::SetBlend(mode.eq_ignore_ascii_case("Blend")));
                        let _ = self.tx.send(Cmd::SetSfNet(sfnet));
                    } else if n.eq_ignore_ascii_case("SfNetFile") {
                        let path = value.clone().unwrap_or_default();
                        let _ = self.tx.send(Cmd::LoadSfNet(path));
                    } else if n.eq_ignore_ascii_case("NnueFile") {
                        let path = value.clone().unwrap_or_default();
                        if !path.is_empty() {
                            let _ = self.tx.send(Cmd::LoadNnue(path));
                        }
                    } else if n.eq_ignore_ascii_case("Book") {
                        let on = !value
                            .as_ref()
                            .map(|v| v.eq_ignore_ascii_case("false") || v == "0")
                            .unwrap_or(false);
                        let _ = self.tx.send(Cmd::SetBook(on));
                    } else if n.eq_ignore_ascii_case("BookFile") {
                        let path = value.clone().unwrap_or_default();
                        let _ = self.tx.send(Cmd::LoadBook(path));
                    } else if n.eq_ignore_ascii_case("Personality") {
                        let on = !value
                            .as_ref()
                            .map(|v| v.eq_ignore_ascii_case("false") || v == "0")
                            .unwrap_or(false);
                        let _ = self.tx.send(Cmd::SetPersonality(on));
                    } else if n.eq_ignore_ascii_case("Ponder") {
                        let on = value
                            .as_ref()
                            .map(|v| v.eq_ignore_ascii_case("true") || v == "1")
                            .unwrap_or(false);
                        self.ponder_on.store(on, Ordering::Relaxed);
                        let _ = self.tx.send(Cmd::SetPonder);
                    } else if n.eq_ignore_ascii_case("Tune") {
                        let _ = self
                            .tx
                            .send(Cmd::SetTune(value.clone().unwrap_or_default()));
                    } else if n.eq_ignore_ascii_case("Clear Hash") {
                        let _ = self.tx.send(Cmd::ClearHash);
                    }
                }
            }
            "position" => self.cmd_position(&parts),
            "go" => self.cmd_go(&parts),
            "stop" => {
                self.stop.store(true, Ordering::Relaxed);
                self.ponder_release.store(true, Ordering::Relaxed);
            }
            "ponderhit" => {
                self.ponder_release.store(true, Ordering::Relaxed);
            }
            "quit" => return false,
            "d" => {
                println!("{}", self.pos.to_fen());
                print_board(&self.pos);
            }
            "perft" => {
                let d = parts.get(1).and_then(|s| s.parse::<u32>().ok()).unwrap_or(4);
                let mut p = self.pos.clone();
                let start = std::time::Instant::now();
                let n = perft(&mut p, d);
                let ms = start.elapsed().as_millis().max(1);
                println!(
                    "perft {} nodes {} time {} nps {}",
                    d,
                    n,
                    ms,
                    n as u128 * 1000 / ms as u128
                );
            }
            "divide" => {
                let d = parts.get(1).and_then(|s| s.parse::<u32>().ok()).unwrap_or(3);
                let mut p = self.pos.clone();
                let mut list = MoveList::default();
                generate(&p, &mut list);
                let snapshot: Vec<Move> = list.as_slice().to_vec();
                let mut total = 0u64;
                for mv in snapshot.iter() {
                    let us = p.side;
                    let u = p.make(*mv);
                    if p.mover_in_check(us) {
                        p.unmake(u);
                        continue;
                    }
                    let n = if d <= 1 { 1 } else { perft(&mut p, d - 1) };
                    p.unmake(u);
                    total += n;
                    println!("{} {}", mv.uci(), n);
                }
                println!("total {}", total);
            }
            "eval" => {
                println!("eval {}", crate::eval::evaluate(&self.pos));
            }
            _ => {}
        }
        true
    }

    fn cmd_position(&mut self, parts: &[&str]) {
        let mut idx = 1;
        if parts.len() < 2 {
            return;
        }
        let mut fen = String::new();
        if parts[1] == "startpos" {
            fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1".to_string();
            idx = 2;
        } else if parts[1] == "fen" {
            idx = 2;
            while idx < parts.len() && parts[idx] != "moves" {
                if !fen.is_empty() {
                    fen.push(' ');
                }
                fen.push_str(parts[idx]);
                idx += 1;
            }
        }
        let pos = match Position::from_fen(&fen) {
            Some(p) => p,
            None => return,
        };
        self.pos = pos;
        self.history.clear();
        self.history.push(self.pos.key);
        if idx < parts.len() && parts[idx] == "moves" {
            idx += 1;
            while idx < parts.len() {
                let txt = parts[idx];
                let mv = match find_move(&self.pos, txt) {
                    Some(m) => m,
                    None => {
                        eprintln!("info string illegal move {}", txt);
                        break;
                    }
                };
                self.pos.make(mv);
                self.history.push(self.pos.key);
                idx += 1;
            }
        }
    }

    fn cmd_go(&mut self, parts: &[&str]) {
        let mut limits = Limits::default();
        let mut ponder = false;
        let mut i = 1;
        while i < parts.len() {
            match parts[i] {
                "depth" => {
                    i += 1;
                    limits.depth = parts.get(i).and_then(|s| s.parse().ok());
                }
                "movetime" => {
                    i += 1;
                    limits.movetime = parts.get(i).and_then(|s| s.parse().ok());
                }
                "nodes" => {
                    i += 1;
                    limits.nodes = parts.get(i).and_then(|s| s.parse().ok());
                }
                "wtime" => {
                    i += 1;
                    limits.wtime = parts.get(i).and_then(|s| s.parse().ok());
                }
                "btime" => {
                    i += 1;
                    limits.btime = parts.get(i).and_then(|s| s.parse().ok());
                }
                "winc" => {
                    i += 1;
                    limits.winc = parts.get(i).and_then(|s| s.parse().ok());
                }
                "binc" => {
                    i += 1;
                    limits.binc = parts.get(i).and_then(|s| s.parse().ok());
                }
                "movestogo" => {
                    i += 1;
                    limits.movestogo = parts.get(i).and_then(|s| s.parse().ok());
                }
                "infinite" => limits.infinite = true,
                "ponder" => {
                    // Only honour `go ponder` when the Ponder option is on.
                    ponder = self.ponder_on.load(Ordering::Relaxed);
                }
                _ => {}
            }
            i += 1;
        }

        self.stop.store(false, Ordering::Relaxed);
        self.ponder_release.store(!ponder, Ordering::Relaxed);
        let _ = self.tx.send(Cmd::Go {
            pos: self.pos.clone(),
            keys: self.history.clone(),
            limits,
            ponder,
        });
    }
}

fn find_move(pos: &Position, txt: &str) -> Option<Move> {
    let mut list = MoveList::default();
    generate(pos, &mut list);
    let want = parse_move(txt)?;
    for &mv in list.as_slice() {
        if mv.from() == want.from() && mv.to() == want.to() {
            if mv.is_promotion() || want.is_promotion() {
                if mv.promo_ptype() == want.promo_ptype() {
                    return Some(mv);
                }
            } else {
                return Some(mv);
            }
        }
    }
    None
}

pub fn print_board(pos: &Position) {
    for r in (0..8).rev() {
        print!("{} ", r + 1);
        for f in 0..8 {
            let p = pos.board[make_sq(f, r) as usize];
            if p == EMPTY {
                print!(". ");
            } else {
                print!("{} ", PIECE_CHARS[p as usize] as char);
            }
        }
        println!();
    }
    println!("  a b c d e f g h");
    println!(
        "side: {} castling: {} ep: {}",
        if pos.side == WHITE { "white" } else { "black" },
        pos.castling,
        if pos.ep == NO_SQ {
            "-".to_string()
        } else {
            sq_name(pos.ep)
        }
    );
}
