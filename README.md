# Catfish

A chess engine written from scratch in Rust: bitboards, magic-bitboard sliding attacks,
legal move generation, alpha-beta search with a transposition table, and a tapered
hand-crafted evaluation.

The name is Stockfish + Mittens: the goal is a bot that climbs the strength ladder and
proves each rung with real games, not a claim that it beats full-strength Stockfish.

## Build

```
cargo build --release
```

The binary is `target/release/catfish` and speaks UCI.

## Use

```
printf 'uci\nposition startpos\ngo movetime 1000\nquit\n' | ./target/release/catfish
```

UCI options: `Hash` (MB, default 64), `Threads` (default 1, up to 32, Lazy SMP),
`EvalType` (`Hand` by default, `NNUE`, `Blend`, or `SFNet`), `SfNetFile`
(default `nets/sf.nnue`), `Book` (default on), `BookFile` (default empty:
the embedded book), `Tune` and `Clear Hash`.

### Opening book

Games with a clock (or `go movetime`) play book theory immediately, without
searching, so opening moves cost no thinking time. The book is a Polyglot
`.bin` built from the Lichess masters database (2,411 moves over 1,490
positions, 12 plies deep, moves weighted by master-game share) and embedded
in the binary (`books/catfish.bin`), so it works from the first move of the
first game. `BookFile` loads an external Polyglot book instead. Analysis
commands with `go depth`, `go nodes` or `go infinite` ignore the book so
fixed-depth results stay reproducible. `tools/arena.py` turns `Book` off by
default for the same reason; pass `--a-opt Book=true` to test with it.

```
# rebuild the book from the Lichess masters explorer (incremental cache)
python3 tools/make_book.py --out books/catfish.bin --cache /tmp/catfish-book-cache
```

### Thinking time and candidates

- Time spent per move is scaled after each completed depth by how settled the
  best move is: the soft limit becomes 0.45x when the best move is at least
  150 cp ahead and unchanged for 3 iterations (or in a decided endgame with
  |score| >= 600 cp and at most 6 non-pawn pieces), 0.7x when unchanged for
  3 iterations, 0.9x after it changed once, and 1.1x when it just changed.
  The iteration in progress is aborted at the soft limit; `go movetime` aims
  for 55% of its budget when the move is settled, never exceeding it.
- Root moves that fall more than 500 cp behind the best at depth >= 8 are
  dropped from the candidate list for that depth.
- When verbose, the search ends with one line listing up to 5 candidate moves
  and their win probability for the side to move (logistic map of the score:
  `100 / (1 + exp(-0.00368208 * cp))`, 100% / 0% for mate). The best move's
  percentage comes from the main search; runner-up moves are re-searched in
  a small capped pass at the same depth, and values more than 100 cp behind
  the best are shown as bounds (`<=`).

```
info string candidates c3d5 56.4% d3d4 <=47.2% c4b3 55.6%
```

`Tune` overrides the search margins for tuning runs without a rebuild, as a
comma-separated `key=value` list: `rfp_imp`, `rfp`, `razor`, `fut`, `lmp_imp`,
`lmp`, `lmr_num`, `lmr_den`, `nmp_base`, `nmp_div`, `hist_div`, `iir` and `se`.
The defaults are the shipped constants; an empty value restores them. `iir`
(internal iterative reduction) and `se` (singular extensions) are off by
default: they measured 47.2% and 49.5% against the shipped search, so they are
kept only as opt-in experiments.

```
setoption name Tune value rfp=120,rfp_imp=90
```

### The ported Stockfish network (`EvalType=SFNet`)

`src/sfnet.rs` is a full Rust port of Stockfish's NNUE architecture: three feature
sets (king-relative piece-square 67584, threats 59808, pawn pairs 4560) feeding a
shared 1024-wide feature transformer, then 92 bucketed heads. It reads Stockfish's
own `.nnue` file directly, so no conversion step is needed:

```
setoption name SfNetFile value nn-cffaa7088d7d.nnue
setoption name EvalType value SFNet
```

The evaluation is verified against Stockfish itself: `tools/check_sfnet.py` runs
Stockfish's `eval` command on a position set and requires the ported value to match
exactly. On 286 positions the two agree on every one.

Accumulators are carried from parent to child by diffing the sorted feature lists,
so only the moves that actually changed are applied. The incremental path is proven
equivalent to a full rebuild: same score and same node count at fixed depth on a set
of positions, and `CATFISH_SFNET_VERIFY=1` recomputes every evaluation and aborts on
any mismatch. It runs about 135k nps against 48k nps for full rebuilds. The
transform, the 32x1024 first layer and the accumulator updates each have an AVX2
path chosen when the CPU is detected, with the plain-Rust version kept as the
fallback; both produce identical numbers. `CATFISH_SFNET_FULL=1` forces the slow path.

The network file itself is not in this repository (it is 138 MB); fetch it from the
Stockfish release you want to match. Because this evaluation is ported from
Stockfish, Catfish is now distributed under the GNU GPL version 3 (see `LICENSE`),
not the MIT licence it used before.

The learned evaluation is opt-in on purpose: `nets/catfish.nnue` is a small net
(16 king buckets x 768 piece-square features -> 128 -> 16 -> 1, quantised) and
does not yet beat the hand eval by a resolved margin, so `Hand` stays the default.
One output unit is 2000 cp; the trainer used to clamp targets at 600 cp, which
saturated every score past a rook and made a queen-down position look like a
rook-down one.

## Training a new evaluation

```
# 1. generate self-play positions (board, side, search score) — resumable:
#    kill it and rerun the same command, it continues at the next game
./target/release/catfish datagen 40000 6 data/pos 12

# 2. fit the network and write nets/catfish.nnue
python3 tools/train.py --data 'data/pos.*.txt' --epochs 10 --out nets/catfish.nnue

# 3. prove it or leave it off
python3 tools/arena.py --a ./target/release/catfish --b ./target/release/catfish \
    --a-opt EvalType=Hand --b-opt EvalType=NNUE --games 300 --movetime 0.06
```

Self-play at depth 6 only teaches the net to copy a weak searcher. `tools/distill.py`
labels positions with Stockfish instead, either from the archived arena games or from
quick Stockfish self-play games, and writes the same `board side score` files:

```
# ~150k positions from 1600 Stockfish self-play games, labelled at 8k nodes
python3 tools/distill.py --selfplay 1600 --play-nodes 400 --nodes 8000 \
    --out data/distill.0.txt

# or from the games already archived in games/
python3 tools/distill.py --pgn 'games/*.pgn' --nodes 25000 --out data/distill.1.txt
```

Labelling is the slow part (~250 positions/s with 4 workers at 8k nodes); the games
themselves take a few minutes.

Depth dominates throughput: 8 threads at depth 6 produce ~55 positions/s, depth 8
is roughly 4x slower and depth 14 finishes barely a game in ten minutes.

Do not run datagen and a match at the same time: they fight for the same cores and the
match reports move timeouts as errors.

Inside the engine, `d`, `eval`, `perft N`, `divide N` are handy for debugging.

## Test

```
cargo test --release
```

The perft suite checks move generation against the published node counts for the six
standard positions (startpos through position 6) plus make/unmake round-trips, and the
magic bitboard tables are verified against a slow reference implementation.

## Matches

`tools/arena.py` plays real games between two UCI engines with paired openings
(each opening twice, colours swapped) and reports score, Elo difference and error bars.
It needs `python-chess`.

```
# Catfish vs Stockfish limited to 400 nodes per move
python3 tools/arena.py --b /path/to/stockfish --b-nodes 400 --a-movetime 0.2 --games 40
```

Per-engine limits: `--a-nodes`, `--b-nodes`, `--a-movetime`, `--b-movetime`,
`--a-tc`, `--b-tc`, `--tc`. Every match is archived: the games go to
`games/<date>-<tag>.pgn` and a summary line to `results/history.jsonl`. Use
`--tag` to label it and `--pgn out.pgn` to also copy the games somewhere else.

## Analysing played games

`tools/analyze.py` replays the archived games, asks Stockfish at a fixed node
budget on every Catfish turn, and reports where the centipawns went:
errors per phase, recurring motifs, and the worst positions as FENs.

```
python3 tools/analyze.py --games-dir games --engine catfish --nodes 120000
# -> reports/analysis-<date>.md
```

`tools/get_stockfish.sh` builds the reference engine from the pinned commit
(`96b1f64`) into `/tmp/sf`, so matches survive a workspace reset.


## Layout

- `src/bitboard.rs` — magic bitboards, attack tables, ray tables
- `src/board.rs` — position, FEN, make/unmake, zobrist hashing
- `src/movegen.rs` — pseudo-legal generation, perft
- `src/eval.rs` — tapered evaluation
- `src/see.rs` — static exchange evaluation
- `src/search.rs` — iterative deepening PVS, TT, quiescence, null move, LMR, Lazy SMP
- `src/tt.rs` — transposition table, shared between search threads with atomic entries
- `src/uci.rs` — UCI protocol and the search worker thread
- `src/book.rs`, `src/book_tables.rs`, `books/catfish.bin` — Polyglot opening book, embedded in the binary
- `tools/make_book.py` — rebuilds the Polyglot book from the Lichess masters explorer
- `tools/arena.py` — match harness, archives every match to `games/` and `results/`
- `tools/analyze.py` — post-tournament analysis with Stockfish, writes `reports/`
- `tools/train.py`, `tools/check_nnue.py` — NNUE trainer and Rust/Python cross-check
- `tools/distill.py` — Stockfish-labelled training data from games or self-play
- `tools/get_stockfish.sh` — rebuilds the pinned reference Stockfish
