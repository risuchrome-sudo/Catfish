#!/usr/bin/env python3
"""Catfish match harness.

Plays real games between two UCI engines, with paired openings (each opening is
played twice with colours swapped) so the error bars reflect the pairing.

Examples:
    python3 tools/arena.py --b /tmp/sf/src/stockfish --b-opt "Skill Level=0" \
        --b-opt "UCI_LimitStrength=true" --games 40 --tc 10+0.1

    python3 tools/arena.py --b /tmp/sf/src/stockfish --nodes 5000 --games 100
"""

import argparse
import concurrent.futures
import math
import os
import random
import subprocess
import sys
import threading
import time

import chess
import chess.engine
import chess.pgn

# A small spread of openings so games are not copies of each other.
# Each entry is a list of UCI moves from the starting position.
OPENINGS = [
    ["e2e4", "e7e5", "g1f3", "b8c6", "f1b5"],
    ["e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "f8c5"],
    ["e2e4", "e7e5", "g1f3", "b8c6", "d2d4"],
    ["e2e4", "c7c5", "g1f3", "d7d6", "d2d4"],
    ["e2e4", "c7c5", "g1f3", "b8c6", "d2d4"],
    ["e2e4", "c7c5", "b1c3", "b8c6", "g2g3"],
    ["e2e4", "e7e6", "d2d4", "d7d5", "b1c3"],
    ["e2e4", "c7c6", "d2d4", "d7d5", "e4e5"],
    ["e2e4", "d7d5", "e4d5", "d8d5", "b1c3"],
    ["e2e4", "g8f6", "e4e5", "f6d5", "d2d4"],
    ["d2d4", "d7d5", "c2c4", "e7e6", "b1c3"],
    ["d2d4", "d7d5", "c2c4", "c7c6", "g1f3"],
    ["d2d4", "d7d5", "c2c4", "d5c4", "g1f3"],
    ["d2d4", "g8f6", "c2c4", "e7e6", "g1f3"],
    ["d2d4", "g8f6", "c2c4", "g7g6", "b1c3"],
    ["d2d4", "g8f6", "c2c4", "e7e5", "d4e5"],
    ["d2d4", "f7f5", "g2g3", "g8f6", "f1g2"],
    ["c2c4", "e7e5", "b1c3", "g8f6", "g1f3"],
    ["c2c4", "c7c5", "g1f3", "g8f6", "d2d4"],
    ["c2c4", "g8f6", "b1c3", "e7e6", "e2e4"],
    ["g1f3", "d7d5", "g2g3", "g8f6", "f1g2"],
    ["g1f3", "g8f6", "c2c4", "g7g6", "b1c3"],
    ["e2e4", "e7e5", "f2f4"],
    ["e2e4", "e7e5", "b1c3", "g8f6", "f1c4"],
]

MAX_PLIES = 400


class EngineSpec:
    def __init__(self, path, options, label, nodes=None, movetime=None, tc=None):
        self.path = path
        self.options = options
        self.label = label
        self.nodes = nodes
        self.movetime = movetime
        self.tc = tc

    def open(self):
        engine = chess.engine.SimpleEngine.popen_uci(self.path)
        for k, v in self.options.items():
            try:
                opt = engine.options[k]
                kind = getattr(opt, "type", "string")
                if kind == "check":
                    engine.options[k] = str(v).lower() in ("true", "1", "yes", "on")
                elif kind in ("spin", "slider"):
                    engine.options[k] = int(v)
                else:
                    engine.options[k] = v
            except Exception as exc:  # noqa: BLE001
                print(f"warning: option {k}={v} rejected: {exc}", file=sys.stderr)
        return engine


def parse_tc(tc):
    if not tc:
        return None
    base, _, inc = tc.partition("+")
    return float(base), float(inc or 0)


def play_game(spec_a, spec_b, opening, a_is_white, default_tc, default_nodes, default_movetime, max_plies):
    """Play one game. Returns (result_for_a, pgn_string, plies)."""
    board = chess.Board()
    for uci in opening:
        board.push(chess.Move.from_uci(uci))

    ea = spec_a.open()
    eb = spec_b.open()
    flagged = None

    def limits_for(spec):
        tc = spec.tc or default_tc
        nodes = spec.nodes if spec.nodes is not None else default_nodes
        movetime = spec.movetime if spec.movetime is not None else default_movetime
        return tc, nodes, movetime

    tc_a, nodes_a, mt_a = limits_for(spec_a)
    tc_b, nodes_b, mt_b = limits_for(spec_b)

    def clock_key(spec_is_white):
        return "a" if spec_is_white else "b"

    clocks = {"a": 0.0, "b": 0.0}
    increments = {"a": 0.0, "b": 0.0}
    tcs = {"a": tc_a, "b": tc_b}
    for k, t in tcs.items():
        if t:
            clocks[k] = t[0]
            increments[k] = t[1]

    try:
        while not board.is_game_over(claim_draw=True):
            if board.ply() >= max_plies:
                break
            a_turn = (board.turn == chess.WHITE) == a_is_white
            engine = ea if a_turn else eb
            key = clock_key(a_turn)
            spec = spec_a if a_turn else spec_b
            tc = spec.tc or default_tc
            nodes = spec.nodes if spec.nodes is not None else default_nodes
            movetime = spec.movetime if spec.movetime is not None else default_movetime
            if nodes:
                limit = chess.engine.Limit(nodes=nodes, time=60)
            elif movetime:
                limit = chess.engine.Limit(time=movetime)
            elif tc:
                limit = chess.engine.Limit(
                    white_clock=clocks[key],
                    black_clock=clocks[key],
                    white_inc=increments[key],
                    black_inc=increments[key],
                )
            else:
                limit = chess.engine.Limit(time=1.0)
            t0 = time.time()
            result = engine.play(board, limit)
            if result.move is None:
                break
            if tc:
                used = time.time() - t0
                clocks[key] -= used
                clocks[key] += increments[key]
                if clocks[key] < -0.5:
                    flagged = board.turn
                    break
            board.push(result.move)
    finally:
        ea.quit()
        eb.quit()

    game = chess.pgn.Game.from_board(board)
    game.headers["Event"] = "Catfish arena"
    game.headers["White"] = spec_a.label if a_is_white else spec_b.label
    game.headers["Black"] = spec_b.label if a_is_white else spec_a.label

    if flagged is not None:
        loser_is_a = (flagged == chess.WHITE) == a_is_white
        res = 0.0 if loser_is_a else 1.0
        winner_is_white = (res == 1.0) == a_is_white
        game.headers["Termination"] = "time forfeit"
    else:
        outcome = board.outcome(claim_draw=True)
        if outcome is None or outcome.winner is None:
            res = 0.5
            winner_is_white = None
            game.headers["Termination"] = "adjudicated draw"
        else:
            a_won = (outcome.winner == chess.WHITE) == a_is_white
            res = 1.0 if a_won else 0.0
            winner_is_white = outcome.winner == chess.WHITE
            game.headers["Termination"] = "checkmate"
    if res == 0.5:
        game.headers["Result"] = "1/2-1/2"
    else:
        game.headers["Result"] = "1-0" if winner_is_white else "0-1"
    return res, str(game), board.ply()


def elo_diff(score):
    if score <= 0.0:
        return -math.inf
    if score >= 1.0:
        return math.inf
    return -400.0 * math.log10(1.0 / score - 1.0)


def pentanomial_elo(pairs):
    """pairs: list of total scores over a colour-swapped pair (0..2)."""
    n = len(pairs)
    if n == 0:
        return 0.0, 0.0, 0.0
    score = sum(pairs) / (2.0 * n)
    elo = elo_diff(score)
    # Variance of the pair score, scaled per game.
    mean = sum(pairs) / n
    var = sum((p - mean) ** 2 for p in pairs) / max(1, n - 1)
    # Standard error of the mean score per game -> Elo scale.
    se_score = math.sqrt(var / n) / 2.0
    if se_score > 0:
        lo = elo_diff(min(0.999999, max(0.000001, score - 1.96 * se_score)))
        hi = elo_diff(min(0.999999, max(0.000001, score + 1.96 * se_score)))
    else:
        lo = hi = elo
    # LOS: probability that A is stronger, normal approximation.
    if se_score == 0:
        los = 1.0 if score > 0.5 else 0.0
    else:
        z = (score - 0.5) / se_score
        los = 0.5 * (1 + math.erf(z / math.sqrt(2)))
    return elo, lo, hi, los


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", default="./target/release/catfish", help="engine A path")
    ap.add_argument("--b", required=True, help="engine B path")
    ap.add_argument("--a-opt", action="append", default=[], help="Name=Value option for A")
    ap.add_argument("--b-opt", action="append", default=[], help="Name=Value option for B")
    ap.add_argument("--games", type=int, default=20, help="total games (rounded to opening pairs)")
    ap.add_argument("--tc", default=None, help="time control, e.g. 10+0.1")
    ap.add_argument("--nodes", type=int, default=None, help="fixed nodes per move for both")
    ap.add_argument("--movetime", type=float, default=None, help="fixed seconds per move")
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--a-nodes", type=int, default=None, help="node limit for A only")
    ap.add_argument("--b-nodes", type=int, default=None, help="node limit for B only")
    ap.add_argument("--a-movetime", type=float, default=None, help="seconds per move for A only")
    ap.add_argument("--b-movetime", type=float, default=None, help="seconds per move for B only")
    ap.add_argument("--a-tc", default=None, help="time control for A only")
    ap.add_argument("--b-tc", default=None, help="time control for B only")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--pgn", default=None)
    ap.add_argument("--max-plies", type=int, default=MAX_PLIES)
    args = ap.parse_args()

    def parse_opts(items):
        out = {}
        for item in items:
            k, _, v = item.partition("=")
            out[k.strip()] = v.strip() if v else "true"
        return out

    spec_a = EngineSpec(
        args.a,
        parse_opts(args.a_opt),
        "A",
        nodes=args.a_nodes,
        movetime=args.a_movetime,
        tc=parse_tc(args.a_tc),
    )
    spec_b = EngineSpec(
        args.b,
        parse_opts(args.b_opt),
        "B",
        nodes=args.b_nodes,
        movetime=args.b_movetime,
        tc=parse_tc(args.b_tc),
    )
    tc = parse_tc(args.tc)

    random.seed(args.seed)
    n_pairs = max(1, args.games // 2)
    jobs = []
    for i in range(n_pairs):
        opening = OPENINGS[i % len(OPENINGS)]
        jobs.append((opening, True))
        jobs.append((opening, False))

    results = [None] * len(jobs)
    lock = threading.Lock()

    def run(idx):
        opening, a_white = jobs[idx]
        try:
            res = play_game(
                spec_a,
                spec_b,
                opening,
                a_white,
                tc,
                args.nodes,
                args.movetime,
                args.max_plies,
            )
        except Exception as exc:  # noqa: BLE001
            return idx, (None, str(exc))
        return idx, res

    done = 0
    t_start = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futures = [pool.submit(run, i) for i in range(len(jobs))]
        for fut in concurrent.futures.as_completed(futures):
            idx, res = fut.result()
            results[idx] = res
            done += 1
            with lock:
                if res[0] is None:
                    print(f"[{done}/{len(jobs)}] ERROR: {res[1]}", file=sys.stderr)
                else:
                    print(
                        f"[{done}/{len(jobs)}] game {idx+1}: "
                        f"{'A wins' if res[0]==1.0 else 'B wins' if res[0]==0.0 else 'draw'}"
                        f" ({res[2]} plies)",
                        flush=True,
                    )

    valid = [r for r in results if r and r[0] is not None]
    errors = len(results) - len(valid)
    pairs = []
    for i in range(0, len(valid), 2):
        if i + 1 < len(valid):
            pairs.append(valid[i][0] + valid[i + 1][0])
        else:
            pairs.append(valid[i][0] * 2)
    wins = sum(1 for r in valid if r[0] == 1.0)
    losses = sum(1 for r in valid if r[0] == 0.0)
    draws = sum(1 for r in valid if r[0] == 0.5)
    if valid:
        score = sum(r[0] for r in valid) / len(valid)
        elo, lo, hi, los = pentanomial_elo(pairs)
        print()
        print(f"games {len(valid)}  +{wins} -{losses} ={draws}  errors {errors}")
        print(f"score {score*100:.1f}%   Elo {elo:+.0f} [{lo:+.0f}, {hi:+.0f}]   LOS {los*100:.1f}%")
        print(f"wall {time.time()-t_start:.0f}s")
        if args.pgn:
            with open(args.pgn, "w") as fh:
                for r in valid:
                    if r[1]:
                        fh.write(r[1])
                        fh.write("\n\n")
    else:
        print("no valid games")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
