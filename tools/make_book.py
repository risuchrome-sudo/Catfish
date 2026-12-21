#!/usr/bin/env python3
"""Build the built-in Polyglot opening book from the Lichess masters database.

Walks the opening tree breadth-first from the start position (default 12 plies),
keeps the two most-played moves per position (plus a third when it is a real
share of the games), weights each move by its share of master games, and writes
a Polyglot .bin file sorted by key. Responses are cached on disk, so an
interrupted run resumes where it stopped.

    python3 tools/make_book.py --out books/catfish.bin --cache /tmp/catfish-book-cache
"""

import argparse
import hashlib
import json
import os
import struct
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

import chess
import chess.polyglot

EXPLORER = "https://explorer.lichess.ovh/masters"
HEADERS = {"User-Agent": "catfish-opening-book-builder/1.0"}
PROMO = {"n": 1, "b": 2, "r": 3, "q": 4}


def encode_move(uci):
    mv = chess.Move.from_uci(uci)
    promo = PROMO.get(uci[4:5], 0) if len(uci) > 4 else 0
    return ((mv.to_square & 63) | ((mv.from_square & 63) << 6) | (promo << 12)) & 0xFFFF


def write_book(path, entries):
    rows = []
    for key, moves in entries.items():
        for uci, weight in moves:
            rows.append((key, encode_move(uci), max(1, min(65535, weight))))
    rows.sort(key=lambda r: (r[0], -r[2], r[1]))
    with open(path, "wb") as f:
        for key, move, weight in rows:
            f.write(struct.pack(">QHHI", key, move, weight, 0))
    return len(rows)


def fetch(fen, cache_dir):
    name = hashlib.sha1(fen.encode()).hexdigest() + ".json"
    path = os.path.join(cache_dir, name)
    if os.path.exists(path):
        try:
            with open(path) as f:
                return json.load(f)
        except (OSError, ValueError):
            pass
    url = EXPLORER + "?" + urllib.parse.urlencode({"fen": fen, "moves": 12})
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=20) as r:
                data = json.load(r)
            tmp = path + ".tmp"
            with open(tmp, "w") as f:
                json.dump(data, f)
            os.replace(tmp, path)
            return data
        except Exception as exc:  # noqa: BLE001 - retry any network/JSON error
            if attempt == 3:
                print(f"error: {fen}: {exc}", file=sys.stderr)
                return None
            time.sleep(1.5 * (attempt + 1))


def crawl(depth, min_games, max_moves, third_share, cache_dir, workers):
    entries = {}
    start = chess.Board()
    frontier = [(start, 0)]
    seen = {start.fen()}
    while frontier:
        batch = [(b, ply) for b, ply in frontier]
        frontier = []
        if not batch:
            break
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(fetch, b.fen(), cache_dir): (b, ply) for b, ply in batch}
            for fut in as_completed(futs):
                board, ply = futs[fut]
                data = fut.result()
                if not data:
                    continue
                moves = []
                for m in data.get("moves", []):
                    cnt = sum(m.get(k) or 0 for k in ("white", "draws", "black"))
                    if cnt >= min_games:
                        moves.append((m["uci"], cnt))
                moves.sort(key=lambda x: (-x[1], x[0]))
                if not moves:
                    continue
                total = sum(c for _, c in moves)
                keep = []
                for i, (uci, cnt) in enumerate(moves):
                    if i < 2 or (i < max_moves and cnt / total >= third_share):
                        if uci not in keep:
                            keep.append(uci)
                keep = keep[:max_moves]
                if not keep:
                    continue
                counts = dict(moves)
                key = chess.polyglot.zobrist_hash(board)
                entries[key] = [
                    (uci, round(counts[uci] * 65535 / total)) for uci in keep
                ]
                if ply + 1 < depth:
                    for uci in keep:
                        mv = chess.Move.from_uci(uci)
                        if mv in board.legal_moves:
                            nb = board.copy(stack=False)
                            nb.push(mv)
                            if nb.fen() not in seen:
                                seen.add(nb.fen())
                                frontier.append((nb, ply + 1))
        print(
            f"positions {len(seen)}  book {len(entries)}  frontier {len(frontier)}",
            file=sys.stderr,
        )
    return entries


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="books/catfish.bin")
    ap.add_argument("--cache", default="/tmp/catfish-book-cache")
    ap.add_argument("--depth", type=int, default=12)
    ap.add_argument("--min-games", type=int, default=200)
    ap.add_argument("--max-moves", type=int, default=3)
    ap.add_argument("--third-share", type=float, default=0.12)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    os.makedirs(args.cache, exist_ok=True)
    entries = crawl(
        args.depth,
        args.min_games,
        args.max_moves,
        args.third_share,
        args.cache,
        args.workers,
    )
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    n = write_book(args.out, entries)
    print(f"wrote {n} entries in {len(entries)} positions to {args.out}")


if __name__ == "__main__":
    main()
