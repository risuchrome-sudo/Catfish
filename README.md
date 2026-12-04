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
`EvalType` (`Hand` by default, or `NNUE` when `nets/catfish.nnue` is present) and
`Clear Hash`.

The learned evaluation is opt-in on purpose: the current network is trained on a small
data set and has not yet beaten the hand eval in a match, so it is not the default.

## Training a new evaluation

```
# 1. generate self-play positions (board, side, search score)
./target/release/catfish datagen 40000 8 data/pos 14

# 2. fit the network and write nets/catfish.nnue
python3 tools/train.py --data 'data/pos.*.txt' --epochs 10 --out nets/catfish.nnue

# 3. prove it or leave it off
python3 tools/arena.py --a ./target/release/catfish --b ./target/release/catfish \
    --a-opt EvalType=Hand --b-opt EvalType=NNUE --games 300 --movetime 0.06
```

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
`--a-tc`, `--b-tc`, `--tc`. Write games out with `--pgn out.pgn`.

## Layout

- `src/bitboard.rs` — magic bitboards, attack tables, ray tables
- `src/board.rs` — position, FEN, make/unmake, zobrist hashing
- `src/movegen.rs` — pseudo-legal generation, perft
- `src/eval.rs` — tapered evaluation
- `src/see.rs` — static exchange evaluation
- `src/search.rs` — iterative deepening PVS, TT, quiescence, null move, LMR, Lazy SMP
- `src/tt.rs` — transposition table, shared between search threads with atomic entries
- `src/uci.rs` — UCI protocol and the search worker thread
- `tools/arena.py` — match harness
