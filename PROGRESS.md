# Catfish — progress log

Updated: campaign start. Read with ROADMAP.md.

## Done

- **M0 — Harness and perft.** `cargo test --release`: 8 tests pass.
  Perft matches published counts for startpos (depth 5, 4 865 609), Kiwipete (depth 4,
  4 085 603), positions 3, 4, 5 and 6; magic bitboards match a slow reference.
- **M1 — Speaks UCI.** `go depth/movetime/nodes/wtime/btime/winc/binc/movestogo/infinite`,
  `stop`, `ucinewgame`, `setoption Hash`. Search runs on a worker thread so the TT
  survives between moves.
- **M2 — Real search.** Iterative deepening PVS with aspiration windows, TT with
  mate-score adjustment, quiescence with SEE-ordered captures, null move, LMR,
  check extension, killers + history + counter-move, reverse futility and razoring.
- **M4 — Lazy SMP.** `Threads` UCI option (1-32). Search threads share one transposition
  table stored as atomic words; a torn read only costs accuracy, never correctness.
- **M3 (partial) — Evaluation.** Tapered eval: material, PSQT, mobility, passed /
  doubled / isolated pawns, rook on open file, bishop pair, king shield and attacker
  count, tempo. Verified symmetric: startpos evaluates to +10 (tempo only) for either
  side to move.
- **Arena.** `tools/arena.py` plays paired-opening matches with per-engine node, movetime
  or clock limits, writes PGN, reports score with pentanomial error bars.

## Bugs found and fixed

- Legality test after `make` checked the wrong king, so every checking move was
  discarded (perft 8890 vs 8902 at depth 3).
- Mate-distance pruning returned `alpha` unconditionally, so the first search returned
  a bogus mate score.
- Passed-pawn test ran before the opponent's pawns were collected, so every white pawn
  counted as passed (+120 cp bias for White).
- Root PV was never assembled, so `info pv` printed one move.

## Measurements

Catfish at 0.2 s/move, single thread, paired openings, real Stockfish builds from source
on this box:

| Stockfish limit | Games | + / - / = | Catfish score |
| --- | --- | --- | --- |
| 400 nodes/move | 20 | +10 -1 =9 | 72.5% |
| 1600 nodes/move | 20 | +4 -8 =8 | 40.0% |
| 6400 nodes/move | 20 | +0 -15 =5 | 12.5% |

Earlier, on the pre-optimisation build: 10/10 vs 200 nodes, 0.5/10 vs 1000 nodes.
So the ladder's break-even sits between 400 and 1600 Stockfish nodes.

A SEE-pruning experiment was added and then reverted after it measured at
-636 Elo against the same binary without it (0-19=1 over 20 games); it is not in the
shipped search.

Lazy SMP (`Threads` option) at equal 0.15 s/move, 4 threads vs 1 thread, 24 games:
+6 -9 =9, 43.8% for the 4-thread side. On this 4-core box, where the single-threaded
opponent already holds a core, there is no measurable gain, so `Threads` defaults to 1.
The option and the shared atomic table stay available for machines with spare cores;
this match cannot resolve anything under about 10% either way.

## Next

- Learned evaluation (the real lever): generate quiet positions from self-play with
  search scores, train a small 768→256→32→1 net, wire it in behind a UCI option, and
  only make it default if it wins a match. Everything else here is worth tens of Elo at
  best; this is worth hundreds.
- Until then: do not add further hand-tuned search terms without a match that resolves
  above the error bars (roughly ±35 Elo at 300 games).

## Run 5 — continuation history, real LMR table, improving flag

Added to `src/search.rs`:

- Continuation history (`cont_hist`, indexed [previous piece][previous to][piece][to])
  feeding quiet-move ordering alongside the plain history table. `prev_pieces` and
  `static_stack` track what to index it with.
- LMR from a real table, `r = round(0.75 + ln(depth) * ln(move) / 2.25)`, replacing
  the old integer-truncated formula that capped at r≈2.
- `improving` flag (static eval vs own previous turn) tightening the reverse-futility
  margin from 90·depth to 70·depth when improving.

Measurements (paired openings, 0.08 s/move, this box reports 16 cores):

```
new vs previous binary
  first cut (aggressive LMR, r from depth 2)   120 games  +37 -52 =31  43.8%  -44
  final settings                               120 games  +50 -43 =27  52.9%  +20 [-29, +71]
  final settings                               300 games +120 -115 =65 50.8%   +6 [-29, +41]
```

Honest reading: **no measurable gain.** The 300-game sample is the one to believe, and
+6 Elo with ±35 error bars is noise. The code is kept because it is not negative and
because continuation history is the structure the later tuning work plugs into, but it
must not be counted as strength.

Lazy SMP re-checked on this 16-core box, 8 threads vs 1 at equal 0.05 s/move, 40 games:
+13 -18 =9, 43.8% for the 8-thread side. Still no gain at short time controls —
thread overhead eats the extra nodes. `Threads` stays at 1 by default.

Conclusions this run:

- Per-node quality, not speed, is the wall. The engine does ~3.7M nps, which is not the
  problem; Stockfish's nodes are worth several times ours.
- Further hand-added search terms are not finding Elo. The next real step is a learned
  evaluation (NNUE-style), which needs training data and a trainer, not more heuristics.

## Run 6 — learned evaluation pipeline (NNUE)

Built the full path to a learned evaluation, since hand-tuned search had stopped
producing measurable Elo (+6 over 300 games, inside the error bars).

New files:

- `src/datagen.rs` — self-play generator. Writes one line per quiet position:
  64 board bytes, side to move, the score the search returned. Random 2–5 ply
  opening, 4% random-move spill for diversity, repetition and material checks so
  games terminate. `catfish datagen <games> <depth> <prefix> <threads>`.
- `src/nnue.rs` — 768→128→16→1 integer network, one perspective, incremental
  accumulator updated by diffing the board before/after a move. Loaded from
  `nets/catfish.nnue` (or the manifest dir), silently absent otherwise.
- `tools/train.py` — numpy trainer with Adam, cosine LR decay, weight decay, a
  97/3 split, and quantised export at the offsets the Rust loader reads.
- `tools/check_nnue.py` + `tests/nnue.rs` — the Rust inference path must reproduce a
  Python reference bit for bit from the same file bytes.
- `EvalType` UCI option (`Hand` default, `NNUE` opt-in).

Three real bugs, each caught by the cross-check test rather than by playing:

1. `piece ^ 6` does not mirror colours for bishops/rooks/queen/king (2^6 = 4).
2. `w2` was written hidden-major and read output-major.
3. The parser added 1 to piece codes, but codes are already 0–11, so black king
   (11) collided with `EMPTY` (12) and 31 pieces became 30.

Speed: moving layer-2 activations to `i16` took evaluated nps from ~1.9M to ~2.5M
(hand eval is ~3.7M).

Measured, NNUE vs Hand, same binary, 0.06 s/move, paired openings:

```
first net (85k positions, 10 epochs, val rmse 353 cp)
100 games  +36 -47 =17   44.5%   -38 Elo [-93, +14]   LOS 7.7%
```

Reading: the net is worse, and the margin is not fully resolved. That is the expected
result for 85k positions — a learned eval needs millions. It stays opt-in; `Hand` is
the default, and the switch only flips after a net wins a resolved match.

Earlier 37/40 match errors were not a code fault: datagen was saturating all 16 cores
and the engines hit move timeouts. Recorded as a rule in ROADMAP.md.

## Decisions

- Strength is measured only by local matches against real Stockfish, with error bars.
- Handicap ladder uses stockfish node limits and time odds, not only Skill Level.
- `panic = "abort"` in release: a crash is a game loss, so bugs must be fixed, not caught.

## Needs a person

Nothing yet.

## 2026-12-05 — the data and match pipeline now survives restarts

The campaign was losing its work: `src/datagen.rs` opened its output with
truncation, and every restart (session end, kill, crash) wiped the previous run —
`data/` held 367 lines after ~14 hours of generation.

**Datagen is resumable.** Each thread appends to `data/pos.<t>.txt` and records
`<games> <bytes>` in `data/pos.<t>.txt.progress` after every completed game
(atomic rename), truncating the data file back to the last complete line on start.
Seeds are a pure function of `(thread, game)`, so a restart replays exactly the
games it had not recorded.

The first version got this wrong and the mistake is worth recording: after
`set_len(offset)` the file cursor sits at 0, so a resumed run silently
*overwrote* the front of the file instead of appending — the length stayed flat,
the game counter advanced, and a kill test that only counted lines "passed".
Fixed with an explicit `seek(SeekFrom::Start(offset))`. The check that actually
proves it now compares bytes: run 3 games, run 5 games, and the first
`<bytes kept>` bytes of the file must be identical afterwards.

```
datagen: thread 0 resuming at game 3 (18160 bytes kept)
first 18160 bytes  md5 1ac96859a5569fda8b70e6fbead3ca81  (unchanged)
254 -> 345 lines, progress "5 24624"
```

The 12 lines spliced by the buggy window were dropped by a format check
(`<64 board chars> <w|b> <score>`); the corpus is clean again.

**Throughput, measured with a kill after 45 s, 8 threads:**

```
depth 6   2490 positions   ~55 pos/s
depth 8      39 positions   one game had not finished flushing
depth 14    no completed game in 8 minutes
```

Depth 14 self-play is unusable for volume: ~1 position/s against ~55 at depth 6,
i.e. ~4x per extra ply. The running job therefore uses **depth 6, 12 threads**
(~80 pos/s, ~290k positions/hour, ~3.5M in a 12 h shift). Labels are weaker than
depth 14 would give; that is the price of reaching a trainable corpus this week.

**Every match is archived.** `tools/arena.py` now always writes
`games/<date>-<tag>.pgn` (with `Date`, `Match`, `CatfishCommit` headers) and appends
a JSON line to `results/history.jsonl` (engines, options, time control, W/L/D, Elo
with error bars, LOS, wall time, commit). `--tag` labels the match; `--pgn` still
copies to an arbitrary path. Engine labels in PGN headers default to the binary
name, so analysis can find Catfish's moves.

**`tools/analyze.py`** replays every archived game, asking Stockfish at a fixed node
budget on each Catfish turn, and writes `reports/analysis-<date>.md`: errors per
phase (opening/middlegame/endgame), recurring motifs (missed mate, hanging piece,
endgame technique, …), and the worst positions as FENs for a regression suite.

Smoke test, 2 real games and one analysed game (Stockfish 3000 nodes/move):

```
analysed 1 games, 25 losing moves -> reports/analysis-2026-12-05.md
5 blunders, 8 mistakes, 12 inaccuracies; 12 of them in the endgame
```

`tools/get_stockfish.sh` rebuilds the reference engine from the pinned commit
`96b1f64` (Stockfish `dev-20261130-96b1f64e`), so matches stay reproducible after
`/tmp` is wiped.
