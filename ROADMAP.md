# Catfish — roadmap

Goal: a from-scratch chess engine in Rust that becomes genuinely strong, with strength
proven by real games and error bars. "Beat Stockfish" means the handicap ladder: Catfish
must win matches against Stockfish at explicit, increasing handicaps (skill level, then
node limits, then time odds). Full-strength Stockfish on equal hardware is out of reach
and will not be claimed.

Local matches only. No Lichess, no online play.

## Milestones

Each milestone is a vertical slice that runs end to end and can be checked by a command.

- **M0 — Harness and perft.** Bitboards, legal move generation, make/unmake, FEN.
  Done when `cargo test` passes the standard perft suite (startpos 6, Kiwipete 5,
  position 3/4/5 from CPW) to the published node counts.
- **M1 — Speaks UCI.** `go depth/movetime/nodes/wtime` etc. Plays a legal, complete game
  against Stockfish through `tools/arena.py` without illegal moves or time forfeits.
- **M2 — Real search.** Iterative deepening PVS, transposition table, quiescence,
  null-move pruning, LMR, killers/history, aspiration windows, check extensions.
  Done when Catfish beats its own M1 binary and scores >50% vs Stockfish skill 0.
- **M3 — Real evaluation.** Tapered eval: material, PSQT, mobility, pawn structure
  (doubled/isolated/passed), king safety, bishop pair, rook files, tempo.
  Done when a tuned build beats the M2 build in a 200-game match with a positive CI.
- **M4 — Time management and threads.** Soft/hard time bounds from the clock, Lazy SMP
  on 4 cores. Done when it plays a 40-game match at 10s+0.1 without forfeits and gains
  Elo over single-threaded.
  Status: Lazy SMP (`Threads` option) and the shared atomic table are implemented and
  smoke-tested (4 threads reach depth 14 in 0.9 s; `go infinite`/`stop` exits cleanly).
  Measured at equal 0.15 s/move, 4 threads vs 1 thread scored 43.8% over 24 games, so
  on this 4-core box it is not an Elo gain and `Threads` defaults to 1. Still to run:
  the 40-game 10s+0.1 match that also proves no time forfeits under a real clock.
- **M5 — Handicap ladder.** Measured ladder: vs SF skill 0 → 5 → 10, then SF at node
  limits. Done when each rung is a positive-score match with error bars, and the highest
  rung won is recorded in PROGRESS.md.
- **M6 — Learned evaluation.** A 768→128→16→1 net (`src/nnue.rs`) with integer
  inference and incremental accumulators, trained by `tools/train.py` on self-play
  data from `catfish datagen`. Located and wired behind the `EvalType` UCI option,
  default `Hand` until a net wins a resolved match.
  Status: pipeline complete and cross-checked against a Python reference
  (`tests/nnue.rs`). First net trained on 85k positions measured **-38 Elo**
  (100 games, LOS 7.7%) against the hand eval at 0.06 s/move. That is the expected
  result for a starved data set, not a verdict on the approach: the net needs
  millions of positions, and the target is for it to beat `Hand` by a resolved
  margin before it becomes the default.
  Data 2026-12-05: datagen is now resumable (progress file per thread, seeds fixed
  per game), so a restart no longer wipes the corpus. Depth 6 at 12 threads runs at
  ~80 positions/s; depth 8 is ~4x slower. Every match is archived with
  `games/*.pgn` + `results/history.jsonl`, and `tools/analyze.py` turns the archive
  into a weakness report.

## Decisions locked

- From scratch in Rust. No Stockfish source is copied; Stockfish is only the opponent.
- 16 cores, 8 GB RAM. TT defaults to 64 MB.
- Matches are run locally with `tools/arena.py` (python-chess, real engine processes).
- Datagen and matches must not run at the same time: sharing the cores caused move
  timeouts that showed up as match errors.

## Needs a person

Nothing yet.
