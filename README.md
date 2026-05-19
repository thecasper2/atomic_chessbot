# atomic_chessbot

A single-file Atomic Chess engine + CLI in Python.

## Install

```sh
uv sync
```

## Play

```sh
# Default: you are White, bot is Black, 5 seconds per bot move
uv run main.py

# Play as Black (bot moves first)
uv run main.py --black

# More (or less) thinking time per bot move
uv run main.py --time 10

# Fixed search depth instead of time
uv run main.py --depth 6

# Start from a custom FEN
uv run main.py --fen "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1"

# Hide per-iteration search info
uv run main.py --quiet
```

Enter moves in SAN (`Nf3`, `exd5`, `O-O`) or UCI (`g1f3`, `e4d5`).

In-game commands: `help`, `board`, `fen`, `moves`, `undo`, `resign`, `quit`.

## How it works

- Uses `python-chess`'s `AtomicBoard` for legal-move generation and the
  variant rules (king explosions, no king captures, adjacent-kings, etc.).
- Search: iterative-deepening alpha-beta with
  - transposition table,
  - killer-move + history heuristics for quiet-move ordering,
  - MVV-LVA for captures, plus a massive bonus for captures that would
    explode the enemy king,
  - quiescence search over captures / promotions,
  - per-move time limit with safe abort (board state preserved via
    `try/finally` around push/pop).
- Evaluation: material + piece-square tables + atomic-specific
  king-explosion threat detection (a piece adjacent to its own king that an
  enemy non-king piece can capture is treated as near-fatal) + simple
  mobility.

