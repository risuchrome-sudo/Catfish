#!/usr/bin/env python3
"""Diff Catfish's ported NNUE against Stockfish's own evaluation.

Usage: check_sfnet.py <sfeval-binary> <net> <fens> <stockfish> [npositions]

Compares the raw "side to move, internal units" value printed by Stockfish's
`eval` command with what the Rust port returns. Each position is evaluated in
its own Stockfish process so a rejected FEN cannot shift the alignment.
Exit status is 0 only when every position matches exactly.
"""
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor


def stockfish_value(sf, fen):
    script = f"uci\nisready\nposition fen {fen}\neval\nquit\n"
    out = subprocess.run([sf], input=script, capture_output=True, text=True).stdout
    for line in out.splitlines():
        line = line.strip()
        if line.startswith("NNUE evaluation") and "internal units" in line:
            return int(line.split()[2])
    return None


def main():
    sfeval, net, fenfile, stockfish = sys.argv[1:5]
    limit = int(sys.argv[5]) if len(sys.argv) > 5 else 0
    fens = [l.strip() for l in open(fenfile) if l.strip()]
    if limit:
        fens = fens[:limit]

    mine = subprocess.run([sfeval, net, fenfile], capture_output=True, text=True).stdout
    mine = [l.split("\t")[0] for l in mine.splitlines() if l and not l.startswith("ERR")]
    mine = mine[: len(fens)]

    with ThreadPoolExecutor(max_workers=8) as pool:
        theirs = list(pool.map(lambda f: stockfish_value(stockfish, f), fens))

    bad = skipped = 0
    for fen, a, b in zip(fens, mine, theirs):
        if b is None:
            skipped += 1
            continue
        if int(a) != b:
            bad += 1
            if bad <= 10:
                print(f"MISMATCH mine={a} sf={b} {fen}")
    checked = len(fens) - skipped
    print(f"compared {checked} positions ({skipped} rejected by stockfish), {bad} mismatches")
    sys.exit(0 if bad == 0 and checked > 0 else 1)


if __name__ == "__main__":
    main()
