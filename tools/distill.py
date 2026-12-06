#!/usr/bin/env python3
"""Build training data from Stockfish labels.

Self-play labels at a fixed depth only teach Catfish to copy itself. This tool
takes positions from real games (PGNs written by the arena) or from quick
Stockfish self-play games and labels each one with Stockfish at a fixed node
budget, so the learned evaluation is fitted to a much stronger judge. Output is
byte-compatible with `catfish datagen`, so tools/train.py reads it unchanged.

    # positions from archived games
    python3 tools/distill.py --pgn 'games/*.pgn' --nodes 25000 \
        --out data/distill-games.txt

    # plus 4000 quick Stockfish games for coverage
    python3 tools/distill.py --selfplay 4000 --play-nodes 400 --nodes 8000 \
        --out data/distill-selfplay.txt

    # label both files in one go
    python3 tools/distill.py --pgn 'games/*.pgn' --selfplay 4000 --nodes 8000 \
        --out data/distill.txt
"""

import argparse
import glob
import random
import sys
from concurrent.futures import ThreadPoolExecutor

import chess
import chess.engine
import chess.pgn


def key_of(board):
    return board.board_fen() + (" w" if board.turn else " b")


def quiet(board):
    return not board.is_check() and not board.is_game_over(claim_draw=False)


def positions(paths, min_ply, max_ply, max_per_game):
    """Quiet positions from archived PGN games, as FEN strings."""
    out = []
    games = 0
    for p in paths:
        with open(p) as f:
            while True:
                game = chess.pgn.read_game(f)
                if game is None:
                    break
                games += 1
                board = game.board()
                taken = 0
                for ply, mv in enumerate(game.mainline_moves()):
                    board.push(mv)
                    if taken >= max_per_game or ply > max_ply:
                        break
                    if ply < min_ply or not quiet(board):
                        continue
                    out.append(board.fen())
                    taken += 1
    print(f"{games} games, {len(out)} positions", file=sys.stderr)
    return out


def selfplay(games, stockfish, play_nodes, open_plies, max_ply, seed, workers):
    """Quick Stockfish self-play games, returning their quiet positions."""

    def play(games_here, seed_here):
        rng = random.Random(seed_here)
        engine = chess.engine.SimpleEngine.popen_uci(stockfish)
        engine.configure({"Threads": 1, "Hash": 32})
        fens = []
        try:
            for _ in range(games_here):
                board = chess.Board()
                for _ in range(rng.randint(0, open_plies)):
                    moves = list(board.legal_moves)
                    if not moves:
                        break
                    board.push(rng.choice(moves))
                for ply in range(max_ply):
                    if board.is_game_over(claim_draw=False):
                        break
                    if ply >= open_plies and quiet(board):
                        fens.append(board.fen())
                    result = engine.play(board, chess.engine.Limit(nodes=play_nodes))
                    if result.move is None:
                        break
                    board.push(result.move)
        finally:
            engine.quit()
        return fens

    per_worker = max(1, games // workers)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        parts = list(pool.map(play, [per_worker] * workers, range(seed, seed + workers)))
    fens = [f for part in parts for f in part]
    print(f"{per_worker * workers} self-play games, {len(fens)} positions", file=sys.stderr)
    return fens


def label(fens, stockfish, nodes, max_score, workers, out_path):
    def worker(chunk, wid):
        engine = chess.engine.SimpleEngine.popen_uci(stockfish)
        engine.configure({"Threads": 1, "Hash": 64})
        lines = []
        try:
            for i, fen in enumerate(chunk):
                board = chess.Board(fen)
                info = engine.analyse(board, chess.engine.Limit(nodes=nodes))
                score = info["score"].pov(board.turn)
                if score.is_mate():
                    continue
                cp = score.score()
                if cp is None or abs(cp) > max_score:
                    continue
                line = ["."] * 64
                for sq, piece in board.piece_map().items():
                    line[sq] = piece.symbol()
                side = "w" if board.turn else "b"
                lines.append("".join(line) + " " + side + " " + str(int(cp)) + "\n")
                if wid == 0 and i % 2000 == 1999:
                    print(f"  worker 0: {i + 1} labelled", file=sys.stderr, flush=True)
        finally:
            engine.quit()
        return lines

    chunk_size = max(1, len(fens) // workers + 1)
    chunks = [fens[i : i + chunk_size] for i in range(0, len(fens), chunk_size)]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(lambda a: worker(*a), [(c, i) for i, c in enumerate(chunks)]))
    lines = [l for part in results for l in part]
    with open(out_path, "w") as f:
        f.writelines(lines)
    print(f"wrote {len(lines)} labelled positions to {out_path}", file=sys.stderr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pgn", default=None, help="glob of PGN files to sample")
    ap.add_argument("--selfplay", type=int, default=0, help="Stockfish self-play games")
    ap.add_argument("--play-nodes", type=int, default=400)
    ap.add_argument("--open-plies", type=int, default=6)
    ap.add_argument("--stockfish", default="/tmp/sf/src/stockfish")
    ap.add_argument("--nodes", type=int, default=8000, help="label search budget")
    ap.add_argument("--min-ply", type=int, default=8)
    ap.add_argument("--max-ply", type=int, default=160)
    ap.add_argument("--max-per-game", type=int, default=60)
    ap.add_argument("--max-score", type=int, default=1500)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="data/distill.0.txt")
    args = ap.parse_args()

    fens = []
    if args.pgn:
        paths = sorted(glob.glob(args.pgn))
        if not paths:
            raise SystemExit(f"no PGNs match {args.pgn}")
        fens += positions(paths, args.min_ply, args.max_ply, args.max_per_game)
    if args.selfplay:
        fens += selfplay(
            args.selfplay,
            args.stockfish,
            args.play_nodes,
            args.open_plies,
            args.max_ply,
            args.seed,
            args.workers,
        )
    if not fens:
        raise SystemExit("no positions: pass --pgn and/or --selfplay")

    seen = set()
    unique = []
    for fen in fens:
        board = chess.Board(fen)
        k = key_of(board)
        if k in seen:
            continue
        seen.add(k)
        unique.append(fen)
    print(f"{len(unique)} unique positions", file=sys.stderr)
    label(unique, args.stockfish, args.nodes, args.max_score, args.workers, args.out)


if __name__ == "__main__":
    main()
