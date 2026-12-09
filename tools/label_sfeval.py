#!/usr/bin/env python3
"""Re-label positions with Stockfish's static evaluation.

`distill.py` copies Stockfish's *search* score, which folds in horizon effects
that a shallow network cannot represent. This tool asks Stockfish for its
network's static evaluation instead (`eval` command), so the network learns the
positional judgement that actually makes Stockfish strong at low node counts.

Output is the same line format as `catfish datagen`: 64 board squares, the side
to move, then the score in centipawns from that side's point of view.
"""
import argparse
import glob
import subprocess
import sys

EMPTY = "."


def squeeze(rank: str) -> str:
    out, run = [], 0
    for ch in rank:
        if ch == EMPTY:
            run += 1
        else:
            if run:
                out.append(str(run))
                run = 0
            out.append(ch)
    if run:
        out.append(str(run))
    return "".join(out)


def to_fen(line: str) -> str:
    board, stm = line[:64], line[65:66]
    ranks = ["".join(board[i * 8:(i + 1) * 8]) for i in range(8)][::-1]
    colour = "w" if stm == "w" else "b"
    return "/".join(squeeze(r) for r in ranks) + f" {colour} - - 0 1"


class Stockfish:
    def __init__(self, path: str):
        self.p = subprocess.Popen(
            [path], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, text=True, bufsize=1,
        )
        self.send("uci")

    def send(self, cmd: str) -> None:
        assert self.p.stdin is not None
        self.p.stdin.write(cmd + "\n")
        self.p.stdin.flush()

    def evaluate(self, fen: str) -> int | None:
        """Static evaluation in centipawns from the side to move's point of view."""
        stm_white = fen.split()[1] == "w"
        self.send(f"position fen {fen}")
        self.send("eval")
        assert self.p.stdout is not None
        value = None
        while True:
            line = self.p.stdout.readline()
            if not line:
                return None
            if line.startswith("Final evaluation"):
                # "Final evaluation       +0.35 (white side)"
                parts = line.split()
                try:
                    value = float(parts[2])
                except (IndexError, ValueError):
                    return None
            elif line.startswith("info string") and "NNUE evaluation" in line:
                continue
            elif line.strip() == "" and value is not None:
                break
        if value is None:
            return None
        cp = int(round(value * 100.0))
        if not stm_white:
            cp = -cp
        return max(-3000, min(3000, cp))

    def close(self) -> None:
        try:
            self.send("quit")
            self.p.wait(timeout=5)
        except Exception:
            self.p.kill()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stockfish", default="/tmp/sf/src/stockfish")
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()

    files = [p for pattern in args.data for p in sorted(glob.glob(pattern))]
    sf = Stockfish(args.stockfish)
    written = skipped = 0
    with open(args.out, "w") as out:
        for path in files:
            with open(path) as fh:
                for line in fh:
                    if len(line) < 68 or args.limit and written >= args.limit:
                        continue
                    board = line[:64]
                    stm = line[65:66]
                    score = sf.evaluate(to_fen(line))
                    if score is None:
                        skipped += 1
                        continue
                    out.write(f"{board} {stm} {score}\n")
                    written += 1
                    if written % 20000 == 0:
                        print(f"  labelled {written}", flush=True)
    sf.close()
    print(f"wrote {args.out}: {written} positions ({skipped} skipped)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
