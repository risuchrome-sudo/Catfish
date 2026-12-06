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

## 2026-12-05 — king-relative features: the net reaches parity with the hand eval

The old net encoded piece x square only (`src/nnue.rs`), so a knight on f3 was
worth the same with the king on g1 and on f7. That is a hard ceiling: no amount
of data fixes it.

**Now 16 king buckets.** `feature()` is `bucket * 768 + piece-square`, the bucket
being the side-to-move king's 4x4 region (files paired, ranks paired) after the
usual black mirroring. `BUCKETS = 16`, net file version 2 (`Nnue::load` still
accepts version 1 and treats it as one bucket, so older nets stay loadable). The
incremental accumulator still updates one column per piece move; a king move
rebuilds that perspective's accumulator instead, which is correct because every
feature of that perspective changes with the bucket.

Three bugs were caught here, each by a check rather than by reading:

- `tools/check_nnue.py` indexed `w1` as a 3-D array with a flat feature index
  (`IndexError: index 1728 is out of bounds for axis 0 with size 16`); it is
  reshaped to `(BUCKETS * 768, HIDDEN)` now.
- `tools/train.py` used `np.clip(..., out=h[sel])`, a fancy-index copy, so the
  hidden layer kept uninitialised memory (`h.max()` = 3.2e33, then NaN weights).
- `BUCKETS` was referenced before it was defined in the trainer.

`tests/nnue.rs` cross-checks the Rust path against the Python reference bit for
bit, including a walk of real plies that compares `push` with `refresh`, so the
king-move rebuild is covered.

**Measured**, `EvalType=Hand` vs `EvalType=NNUE`, paired openings, 0.05-0.06 s/move:

```
king-bucket net v3   400 games  53.0%  +21 Elo [-12, +54]  LOS 89.5%   0 errors
king-bucket net v3   139 games  48.9%   -7 Elo [-61, +45]  LOS 39%
flat net (2026-12-04) 100 games 44.5%  -38 Elo [-93, +14]  LOS 7.7%
```

The 139-game run was played under CPU overload and lost 11 games to engine-startup
timeouts, which is why it reads low; the 400-game run is the number to trust.
LOS 89.5% is not the 95% the project requires, so the default stays `Hand`.

That also exposed a harness bug: `SimpleEngine.popen_uci` gives up after 10 s for
`uciok`, and 20 engine processes on 16 busy cores exceed that, producing phantom
"ERROR:" games (empty message, because `EngineTerminatedError`/`TimeoutError` have
no text). `EngineSpec.open` now passes `timeout=60`, and 400 games at concurrency 8
produced zero errors.

Both archives are in `games/` and `results/history.jsonl`. Parity reached, not
beaten: training data was ~600k depth-6 positions, and val RMSE 311 cp is high
because depth-6 self-play scores are noisy labels. The next lever is the target,
not the architecture: label positions with Stockfish at a few thousand nodes and
train on those (distillation), which costs roughly an hour per 600k positions at
~1 Mnps and gives a far cleaner signal.

## 2026-12-06 — first ladder rung measured, distillation tried and rejected

This run was on a 4-core, 8 GB box, so the numbers below come from 3 concurrent
games at 0.05-0.2 s/move, not the 16-core setup the earlier entries used.

**Ladder baseline** (Catfish 0.2 s/move, 60 games each, paired openings):

| Opponent | W-L-D | Score | Elo | LOS |
|---|---|---|---|---|
| SF limited to 400 nodes | 27-9-26 | 66.7% | +120 | 99% |
| SF limited to 1600 nodes | 5-23-32 | 35.0% | -107 | 0% |

Break-even is between the two: the highest rung Catfish wins with error bars is
SF at 400 nodes; SF at 1600 nodes still wins by a wide margin.

**Distillation** (`tools/distill.py`, the lever M6 named). Positions from real
games or quick Stockfish self-play, labelled by Stockfish at a fixed node budget,
written in the `datagen` format so `tools/train.py` reads them unchanged.

| Data | Labels | Games | Score | Elo | LOS |
|---|---|---|---|---|---|
| 35,465 positions from 659 archived games | 25k nodes | 200 | 47.5% | -17 | 20% |
| 144,984 positions from 1600 SF self-play games | 8k nodes | 300 | 45.7% | -30 | 6% |

Both lose to the hand eval, and the bigger corpus is worse, not better. The
trainer agrees: train RMS falls to 43 cp while val RMSE sticks at 335 cp with
85% sign accuracy, i.e. the net memorises positions instead of generalising.

The honest reading is that the labels are no longer the bottleneck, the model is.
768 -> 128 -> 16 -> 1 with 16 king buckets cannot express what the hand eval
already has (mobility, king safety, pawn structure, rook files), so fitting it to
Stockfish only adds noise. Distillation is parked until the net has more capacity
(wider hidden layer, more buckets, or hand-eval feature injection); `Hand` stays
the default, and `nets/catfish.nnue` is not committed because no net has earned it.
## 2026-12-06 (later) — pruning measured against the real opponent, and an NNUE bug

**Pruning.** Two variants of "prune before you search" were built and each was
measured twice: against the previous build, and against the ladder.

- Aggressive (futility at depth <= 4, late move pruning to depth 6, SEE capture
  pruning, history-adjusted LMR): 84.5% vs the previous build at 50 ms
  (400 games, +295 Elo, LOS 100%), but only 22.5% vs SF-1600 at 200 ms where the
  previous build scored 28.5%. Self-play said +295, Stockfish said -65: rejected.
- Mild (futility depth <= 2, LMP to depth 5, SEE pruning depth <= 3, same LMR):
  88.2% vs the previous build at 200 ms (300 games, 253-24-23, +349 Elo, LOS 100%)
  and 29.5% vs SF-1600 at 200 ms against 28.5% for the previous build. Kept: it is
  level-to-slightly-positive against the real opponent and much faster internally.

The lesson worth writing down: self-play Elo against your own previous binary is
not evidence. Pruning that doubles depth wins those games by hundreds of points and
buys nothing against a stronger evaluator. The ladder has to be the referee.

**NNUE bug (real, fixed).** The trainer clamped its training target to one output
unit, and one unit was 600 cp, so every Stockfish score past 600 cp was flattened
onto the same saturated value: a queen-up position and a rook-up position both came
out as 600. `tools/train.py` now uses a 2000 cp output unit.

| Net | Queen up | Val RMSE | vs hand (300 games) |
|---|---|---|---|
| 600 cp unit | 600 cp | 335 | 45.7%, -30 Elo, LOS 6% |
| 2000 cp unit | 1162 cp | 277 | 49.2%, -6 Elo, LOS 38% |
| 2000 cp unit, both corpora | 1162 cp | 277 | 49.3%, -5 Elo, LOS 40% |

The fix is worth ~25 Elo but the net still has not beaten the hand eval by a
resolved margin, so `Hand` stays the default and no net is committed.
