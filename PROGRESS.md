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

## Decisions

- Strength is measured only by local matches against real Stockfish, with error bars.
- Handicap ladder uses stockfish node limits and time odds, not only Skill Level.
- `panic = "abort"` in release: a crash is a game loss, so bugs must be fixed, not caught.

## Needs a person

Nothing yet.
