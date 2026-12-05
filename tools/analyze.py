#!/usr/bin/env python3
"""Post-tournament analysis of archived Catfish games.

Replays every game in games/*.pgn, asks Stockfish for its best move at a fixed
node budget on each position where the engine under review is to move, and
measures how much the played move lost against that best move. The report ranks
the recurring weaknesses by phase and motif, and keeps the worst positions as
FENs so they can become a regression suite.

Example:
    python3 tools/analyze.py --games-dir games --engine catfish --nodes 120000
"""

import argparse
import collections
import datetime
import glob
import os
import sys

import chess
import chess.engine
import chess.pgn

BLUNDER = 200
MISTAKE = 100
INACCURACY = 50
MATE_CP = 9000

PIECE_VALUE = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
}


def material(board, colour):
    return sum(v * len(board.pieces(p, colour)) for p, v in PIECE_VALUE.items())


def phase_of(board):
    if board.ply() < 20:
        return "opening"
    heavy = material(board, chess.WHITE) + material(board, chess.BLACK)
    heavy -= 9 * (
        len(board.pieces(chess.QUEEN, chess.WHITE))
        + len(board.pieces(chess.QUEEN, chess.BLACK))
    )
    return "endgame" if heavy <= 13 else "middlegame"


def score_cp(info, side_to_move):
    return info["score"].pov(side_to_move).score(mate_score=MATE_CP)


def classify(board, played, best_cp, loss, after_info):
    """Name the most likely reason a move lost ground."""
    if best_cp >= MATE_CP:
        return "missed mate"
    reply = after_info["pv"][0] if after_info.get("pv") else None
    if reply is not None:
        b = board_after(board, played)
        if b.is_capture(reply):
            captured = b.piece_at(reply.to_square)
            if captured is not None and PIECE_VALUE[captured.piece_type] >= 3:
                return "left a piece hanging"
    phase = phase_of(board)
    if phase == "endgame":
        return "endgame technique"
    if phase == "opening":
        return "opening knowledge"
    return "tactical oversight" if loss >= BLUNDER else "positional slip"


def board_after(board, move):
    b = board.copy(stack=False)
    b.push(move)
    return b


def first_line(engine, board, nodes):
    """analyse() returns a dict for multipv=1 and a list otherwise."""
    info = engine.analyse(board, chess.engine.Limit(nodes=nodes))
    return info[0] if isinstance(info, list) else info


def analyze_game(game, engine, engine_name, nodes):
    board = game.board()
    white = game.headers.get("White", "")
    black = game.headers.get("Black", "")
    is_white = engine_name.lower() in white.lower()
    is_black = engine_name.lower() in black.lower()
    if not (is_white or is_black):
        return None

    findings = []
    for move in game.mainline_moves():
        tracked = (board.turn == chess.WHITE) == is_white
        if tracked:
            best_info = first_line(engine, board, nodes)
            best_move = best_info["pv"][0]
            best_cp = score_cp(best_info, board.turn)
            after = board_after(board, move)
            after_info = first_line(engine, after, nodes)
            played_cp = -score_cp(after_info, after.turn)
            loss = max(0, min(best_cp, MATE_CP) - max(played_cp, -MATE_CP))
            if loss >= INACCURACY:
                tag = (
                    "blunder"
                    if loss >= BLUNDER
                    else "mistake"
                    if loss >= MISTAKE
                    else "inaccuracy"
                )
                findings.append(
                    {
                        "fen": board.fen(),
                        "played": board.san(move),
                        "best": board.san(best_move) if best_move in board.legal_moves else "?",
                        "loss": int(loss),
                        "tag": tag,
                        "phase": phase_of(board),
                        "motif": classify(board, move, best_cp, loss, after_info),
                        "move_no": board.fullmove_number,
                    }
                )
        board.push(move)
    return {
        "findings": findings,
        "result": game.headers.get("Result", "*"),
        "white": white,
        "black": black,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games-dir", default="games")
    ap.add_argument("--engine", default="catfish", help="PGN name of the engine under review")
    ap.add_argument("--stockfish", default=os.environ.get("STOCKFISH", "stockfish"))
    ap.add_argument("--nodes", type=int, default=120000)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--max-games", type=int, default=0)
    ap.add_argument("--max-findings", type=int, default=12)
    ap.add_argument("--out-dir", default="reports")
    args = ap.parse_args()

    paths = sorted(glob.glob(os.path.join(args.games_dir, "*.pgn")))
    if not paths:
        print(f"no PGN files in {args.games_dir}", file=sys.stderr)
        return 1

    engine = chess.engine.SimpleEngine.popen_uci(args.stockfish)
    engine.configure({"Threads": args.threads, "Hash": 256})

    games_done = 0
    totals = collections.Counter()
    by_phase = collections.defaultdict(collections.Counter)
    by_motif = collections.Counter()
    losses = []
    worst = []
    results = collections.Counter()

    try:
        stop = False
        for path in paths:
            with open(path) as fh:
                while not stop:
                    game = chess.pgn.read_game(fh)
                    if game is None:
                        break
                    if args.max_games and games_done >= args.max_games:
                        stop = True
                        break
                    report = analyze_game(game, engine, args.engine, args.nodes)
                    if report is None:
                        continue
                    games_done += 1
                    results[report["result"]] += 1
                    for f in report["findings"]:
                        totals[f["tag"]] += 1
                        by_phase[f["phase"]][f["tag"]] += 1
                        by_motif[f["motif"]] += 1
                        losses.append(f["loss"])
                        worst.append({**f, "game": os.path.basename(path)})
                    worst.sort(key=lambda f: -f["loss"])
                    del worst[args.max_findings :]
            if stop:
                break
    finally:
        engine.quit()

    moves = sum(totals.values())
    avg = sum(losses) / len(losses) if losses else 0.0
    date = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d")
    os.makedirs(args.out_dir, exist_ok=True)
    out_path = os.path.join(args.out_dir, f"analysis-{date}.md")

    lines = [
        f"# Catfish game analysis — {date}",
        "",
        f"Engine under review: `{args.engine}`. Stockfish budget: {args.nodes} nodes/move.",
        f"Games analysed: {games_done}.",
        "",
        "## Results in the archive",
        "",
    ]
    for res, n in sorted(results.items()):
        lines.append(f"- {res}: {n}")
    lines += [
        "",
        "## Error profile",
        "",
        f"- moves losing >= {INACCURACY} cp: {moves} in {games_done} games",
        f"- blunders >= {BLUNDER} cp: {totals['blunder']}",
        f"- mistakes >= {MISTAKE} cp: {totals['mistake']}",
        f"- inaccuracies >= {INACCURACY} cp: {totals['inaccuracy']}",
        f"- average loss on those moves: {avg:.0f} cp",
        "",
        "## Where the errors happen",
        "",
        "| phase | blunders | mistakes | inaccuracies |",
        "|---|---|---|---|",
    ]
    for phase in ("opening", "middlegame", "endgame"):
        c = by_phase[phase]
        lines.append(f"| {phase} | {c['blunder']} | {c['mistake']} | {c['inaccuracy']} |")
    lines += ["", "## Recurring motifs", ""]
    if by_motif:
        for motif, n in by_motif.most_common():
            lines.append(f"- {motif}: {n}")
    else:
        lines.append("- none")
    lines += ["", "## Worst positions", ""]
    for f in worst:
        lines += [
            f"### move {f['move_no']} ({f['phase']}, {f['tag']}, -{f['loss']} cp, {f['game']})",
            "",
            "```",
            f"FEN    {f['fen']}",
            f"played {f['played']}   best {f['best']}",
            "```",
            "",
        ]
    with open(out_path, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"analysed {games_done} games, {moves} losing moves -> {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
