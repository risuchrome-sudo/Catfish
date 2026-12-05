#!/usr/bin/env bash
# Provision the reference Stockfish used by tools/arena.py and tools/analyze.py.
#
# The engine is built from a pinned commit so matches stay reproducible across
# workspace resets; /tmp is wiped, so rebuild with this script after one.
set -euo pipefail

SF_TAG="${SF_TAG:-dev-20261130-96b1f64e}"
SF_COMMIT="${SF_COMMIT:-96b1f64}"
SF_DIR="${SF_DIR:-/tmp/sf}"

if [ -x "$SF_DIR/src/stockfish" ]; then
    echo "stockfish already built at $SF_DIR/src/stockfish"
    "$SF_DIR/src/stockfish" <<<"uci" | head -1
    exit 0
fi

git clone https://github.com/official-stockfish/Stockfish.git "$SF_DIR"
git -C "$SF_DIR" checkout "$SF_COMMIT"
make -C "$SF_DIR/src" -j"$(nproc)" build ARCH=x86-64-modern
echo "built $SF_DIR/src/stockfish ($SF_TAG)"
