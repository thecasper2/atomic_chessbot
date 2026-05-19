"""
Atomic Chess engine + CLI.

Run:  uv run main.py                # play as White vs. the bot
      uv run main.py --black        # play as Black (bot moves first)
      uv run main.py --time 8       # give the bot 8 seconds / move
      uv run main.py --depth 6      # fixed-depth search instead of time
      uv run main.py --fen "<FEN>"  # start from a custom position

Enter moves in SAN ("Nf3", "exd5", "O-O") or UCI ("g1f3", "e4d5").
Type "help", "board", "fen", "moves", "undo", "resign", or "quit".
"""

from __future__ import annotations

import argparse
import sys
import time
from typing import Optional

import chess
import chess.variant


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

PIECE_VALUES = {
    chess.PAWN: 100,
    chess.KNIGHT: 320,
    chess.BISHOP: 330,
    chess.ROOK: 500,
    chess.QUEEN: 900,
    chess.KING: 0,  # king explosion = variant loss, handled separately
}

# Piece-square tables (White's POV; mirrored for Black).
PST_PAWN = [
     0,  0,  0,  0,  0,  0,  0,  0,
     5, 10, 10,-20,-20, 10, 10,  5,
     5, -5,-10,  0,  0,-10, -5,  5,
     0,  0,  0, 20, 20,  0,  0,  0,
     5,  5, 10, 25, 25, 10,  5,  5,
    10, 10, 20, 30, 30, 20, 10, 10,
    50, 50, 50, 50, 50, 50, 50, 50,
     0,  0,  0,  0,  0,  0,  0,  0,
]
PST_KNIGHT = [
    -50,-40,-30,-30,-30,-30,-40,-50,
    -40,-20,  0,  5,  5,  0,-20,-40,
    -30,  5, 10, 15, 15, 10,  5,-30,
    -30,  0, 15, 20, 20, 15,  0,-30,
    -30,  5, 15, 20, 20, 15,  5,-30,
    -30,  0, 10, 15, 15, 10,  0,-30,
    -40,-20,  0,  0,  0,  0,-20,-40,
    -50,-40,-30,-30,-30,-30,-40,-50,
]
PST_BISHOP = [
    -20,-10,-10,-10,-10,-10,-10,-20,
    -10,  5,  0,  0,  0,  0,  5,-10,
    -10, 10, 10, 10, 10, 10, 10,-10,
    -10,  0, 10, 10, 10, 10,  0,-10,
    -10,  5,  5, 10, 10,  5,  5,-10,
    -10,  0,  5, 10, 10,  5,  0,-10,
    -10,  0,  0,  0,  0,  0,  0,-10,
    -20,-10,-10,-10,-10,-10,-10,-20,
]
PST_ROOK = [
      0,  0,  5, 10, 10,  5,  0,  0,
     -5,  0,  0,  0,  0,  0,  0, -5,
     -5,  0,  0,  0,  0,  0,  0, -5,
     -5,  0,  0,  0,  0,  0,  0, -5,
     -5,  0,  0,  0,  0,  0,  0, -5,
     -5,  0,  0,  0,  0,  0,  0, -5,
      5, 10, 10, 10, 10, 10, 10,  5,
      0,  0,  0,  0,  0,  0,  0,  0,
]
PST_QUEEN = [
    -20,-10,-10, -5, -5,-10,-10,-20,
    -10,  0,  5,  0,  0,  0,  0,-10,
    -10,  5,  5,  5,  5,  5,  0,-10,
      0,  0,  5,  5,  5,  5,  0, -5,
     -5,  0,  5,  5,  5,  5,  0, -5,
    -10,  0,  5,  5,  5,  5,  0,-10,
    -10,  0,  0,  0,  0,  0,  0,-10,
    -20,-10,-10, -5, -5,-10,-10,-20,
]
# In atomic the king can't capture, so keep it tucked back, but not in a corner
# where it gets boxed in by its own pieces.
PST_KING = [
     20, 30, 10,  0,  0, 10, 30, 20,
     20, 20,  0,  0,  0,  0, 20, 20,
    -10,-20,-20,-20,-20,-20,-20,-10,
    -20,-30,-30,-40,-40,-30,-30,-20,
    -30,-40,-40,-50,-50,-40,-40,-30,
    -30,-40,-40,-50,-50,-40,-40,-30,
    -30,-40,-40,-50,-50,-40,-40,-30,
    -30,-40,-40,-50,-50,-40,-40,-30,
]

PSTS = {
    chess.PAWN: PST_PAWN,
    chess.KNIGHT: PST_KNIGHT,
    chess.BISHOP: PST_BISHOP,
    chess.ROOK: PST_ROOK,
    chess.QUEEN: PST_QUEEN,
    chess.KING: PST_KING,
}


def _pst(piece_type: int, color: bool, square: int) -> int:
    table = PSTS[piece_type]
    if color == chess.WHITE:
        return table[square]
    return table[chess.square_mirror(square)]


MATE = 1_000_000
INF = 10_000_000


def evaluate(board: chess.variant.AtomicBoard) -> int:
    """Static evaluation from the side-to-move's perspective."""
    if board.is_variant_loss():
        return -MATE
    if board.is_variant_win():
        return MATE
    if (
        board.is_variant_draw()
        or board.is_insufficient_material()
        or board.is_fifty_moves()
        or board.is_repetition(3)
    ):
        return 0

    score_white = 0
    for square, piece in board.piece_map().items():
        v = PIECE_VALUES[piece.piece_type] + _pst(piece.piece_type, piece.color, square)
        if piece.color == chess.WHITE:
            score_white += v
        else:
            score_white -= v

    # ------------------------------------------------------------------
    # Atomic-specific: king-explosion threat detection.
    # A non-king piece adjacent to its own king, attacked by an enemy
    # non-king piece, means one capture explodes the king => instant loss.
    # ------------------------------------------------------------------
    for color in (chess.WHITE, chess.BLACK):
        king_sq = board.king(color)
        if king_sq is None:
            continue
        enemy = not color
        adj_mask = chess.BB_KING_ATTACKS[king_sq]
        danger = 0
        for sq in chess.scan_forward(adj_mask):
            piece = board.piece_at(sq)
            if piece is None or piece.color != color or piece.piece_type == chess.KING:
                continue
            for a in board.attackers(enemy, sq):
                ap = board.piece_at(a)
                if ap and ap.piece_type != chess.KING:
                    danger += 250
                    break
        # Side to move whose king is in danger is in much worse shape
        # because the opponent strikes immediately.
        if danger:
            if color == board.turn:
                danger += 500
            if color == chess.WHITE:
                score_white -= danger
            else:
                score_white += danger

    # Cheap mobility term (side to move only — accurate, cheap)
    mob = board.legal_moves.count()
    if board.turn == chess.WHITE:
        score_white += 2 * mob
    else:
        score_white -= 2 * mob

    return score_white if board.turn == chess.WHITE else -score_white


# ---------------------------------------------------------------------------
# Search
# ---------------------------------------------------------------------------

EXACT, LOWER, UPPER = 0, 1, 2


class SearchAborted(Exception):
    pass


class Engine:
    def __init__(self, time_limit: float = 5.0, max_depth: int = 64):
        self.time_limit = time_limit
        self.max_depth = max_depth
        self.tt: dict = {}
        self.killers: list[list[Optional[chess.Move]]] = [
            [None, None] for _ in range(128)
        ]
        self.history: dict = {}
        self.nodes = 0
        self.start = 0.0
        self.stop_flag = False
        # Best move found at the root during the current iteration.
        self._root_best_move: Optional[chess.Move] = None
        self._root_best_score: int = 0

    def _check_time(self) -> None:
        if (self.nodes & 4095) == 0:
            if time.time() - self.start > self.time_limit:
                self.stop_flag = True
                raise SearchAborted()

    def _score_move(
        self,
        board: chess.variant.AtomicBoard,
        move: chess.Move,
        tt_move: Optional[chess.Move],
        ply: int,
    ) -> int:
        if tt_move is not None and move == tt_move:
            return 10_000_000

        score = 0
        is_cap = board.is_capture(move)
        if is_cap:
            # Captures adjacent to enemy king explode him → game over!
            enemy_king = board.king(not board.turn)
            if enemy_king is not None and chess.square_distance(move.to_square, enemy_king) <= 1:
                # But the capturing piece is also adjacent → we'd blow up too.
                # Only winning if our own king is NOT adjacent.
                my_king = board.king(board.turn)
                if my_king is not None and chess.square_distance(move.to_square, my_king) > 1:
                    score += 9_000_000

            victim = board.piece_at(move.to_square)
            attacker = board.piece_at(move.from_square)
            v_val = PIECE_VALUES[victim.piece_type] if victim else 100  # en passant
            a_val = PIECE_VALUES[attacker.piece_type] if attacker else 0
            score += 1_000_000 + v_val * 10 - a_val
        else:
            k0, k1 = self.killers[ply]
            if move == k0:
                score += 900_000
            elif move == k1:
                score += 800_000
            score += self.history.get(
                (board.turn, move.from_square, move.to_square), 0
            )

        if move.promotion:
            score += 500_000 + PIECE_VALUES.get(move.promotion, 0)

        return score

    def _qsearch(
        self,
        board: chess.variant.AtomicBoard,
        alpha: int,
        beta: int,
        ply: int,
    ) -> int:
        self.nodes += 1
        self._check_time()

        if board.is_variant_loss():
            return -MATE + ply
        if board.is_variant_win():
            return MATE - ply
        if (
            board.is_variant_draw()
            or board.is_insufficient_material()
            or board.is_fifty_moves()
            or board.is_repetition(3)
        ):
            return 0

        stand_pat = evaluate(board)
        if stand_pat >= beta:
            return beta
        if stand_pat > alpha:
            alpha = stand_pat

        moves = [m for m in board.legal_moves if board.is_capture(m) or m.promotion]
        moves.sort(key=lambda m: self._score_move(board, m, None, ply), reverse=True)

        for move in moves:
            board.push(move)
            try:
                score = -self._qsearch(board, -beta, -alpha, ply + 1)
            finally:
                board.pop()
            if score >= beta:
                return beta
            if score > alpha:
                alpha = score
        return alpha

    def _search(
        self,
        board: chess.variant.AtomicBoard,
        depth: int,
        alpha: int,
        beta: int,
        ply: int,
    ) -> int:
        self.nodes += 1
        self._check_time()

        if board.is_variant_loss():
            return -MATE + ply
        if board.is_variant_win():
            return MATE - ply
        if ply > 0 and (
            board.is_variant_draw()
            or board.is_insufficient_material()
            or board.is_fifty_moves()
            or board.is_repetition(3)
        ):
            return 0

        if depth <= 0:
            return self._qsearch(board, alpha, beta, ply)

        orig_alpha = alpha
        key = board._transposition_key()
        tt_move: Optional[chess.Move] = None
        entry = self.tt.get(key)
        if entry is not None:
            e_depth, e_score, e_flag, e_move = entry
            tt_move = e_move
            if ply > 0 and e_depth >= depth:
                if e_flag == EXACT:
                    return e_score
                if e_flag == LOWER and e_score >= beta:
                    return e_score
                if e_flag == UPPER and e_score <= alpha:
                    return e_score

        moves = list(board.legal_moves)
        if not moves:
            return 0  # stalemate-ish

        moves.sort(key=lambda m: self._score_move(board, m, tt_move, ply), reverse=True)

        best_score = -INF
        best_move: Optional[chess.Move] = None

        for move in moves:
            board.push(move)
            try:
                score = -self._search(board, depth - 1, -beta, -alpha, ply + 1)
            finally:
                board.pop()

            if score > best_score:
                best_score = score
                best_move = move
            if score > alpha:
                alpha = score
            if alpha >= beta:
                if not board.is_capture(move):
                    k = self.killers[ply]
                    if k[0] != move:
                        k[1] = k[0]
                        k[0] = move
                    hkey = (board.turn, move.from_square, move.to_square)
                    self.history[hkey] = self.history.get(hkey, 0) + depth * depth
                break

        if best_score <= orig_alpha:
            flag = UPPER
        elif best_score >= beta:
            flag = LOWER
        else:
            flag = EXACT
        self.tt[key] = (depth, best_score, flag, best_move)
        return best_score

    def _search_root(
        self,
        board: chess.variant.AtomicBoard,
        depth: int,
    ) -> tuple[int, Optional[chess.Move]]:
        """Search the root position, returning (score, best_move).
        Updates best move incrementally so that an aborted search still
        yields the best move found so far at this depth."""
        alpha, beta = -INF, INF
        key = board._transposition_key()
        tt_move: Optional[chess.Move] = None
        entry = self.tt.get(key)
        if entry is not None:
            tt_move = entry[3]
        # Use the previous iteration's best move first if we have one.
        if self._root_best_move is not None:
            tt_move = self._root_best_move

        moves = list(board.legal_moves)
        # Filter tt_move if it's no longer legal (defensive)
        if tt_move is not None and tt_move not in moves:
            tt_move = None
        moves.sort(key=lambda m: self._score_move(board, m, tt_move, 0), reverse=True)

        best_score = -INF
        best_move: Optional[chess.Move] = moves[0]

        for move in moves:
            board.push(move)
            try:
                score = -self._search(board, depth - 1, -beta, -alpha, 1)
            finally:
                board.pop()

            if score > best_score:
                best_score = score
                best_move = move
                # Publish incrementally so an abort still leaves a valid move.
                self._root_best_move = best_move
                self._root_best_score = best_score
            if score > alpha:
                alpha = score

        # Store at root
        self.tt[key] = (depth, best_score, EXACT, best_move)
        return best_score, best_move

    def choose_move(
        self,
        board: chess.variant.AtomicBoard,
        verbose: bool = True,
    ) -> chess.Move:
        self.nodes = 0
        self.start = time.time()
        self.stop_flag = False
        self.killers = [[None, None] for _ in range(128)]
        self._root_best_move = None
        self._root_best_score = 0

        legal = list(board.legal_moves)
        if not legal:
            raise RuntimeError("No legal moves.")

        # Fallback safety: always have a legal move ready.
        best_move: chess.Move = legal[0]
        best_score = 0

        for depth in range(1, self.max_depth + 1):
            # Reset per-iteration root best so we re-rank from scratch
            iter_prev_best = self._root_best_move
            self._root_best_move = None
            try:
                score, move = self._search_root(board, depth)
            except SearchAborted:
                # Partial iteration: keep whatever this iteration found, if any
                if self._root_best_move is not None and self._root_best_move in legal:
                    best_move = self._root_best_move
                    best_score = self._root_best_score
                else:
                    # Restore from previous completed iteration
                    self._root_best_move = iter_prev_best
                break

            if move is not None and move in legal:
                best_move = move
                best_score = score

            elapsed = time.time() - self.start
            if verbose:
                nps = int(self.nodes / max(elapsed, 1e-6))
                try:
                    pv_san = board.san(best_move)
                except Exception:
                    pv_san = best_move.uci()
                print(
                    f"  depth {depth:>2}  score {best_score:+7d}  "
                    f"nodes {self.nodes:>8}  {elapsed:5.2f}s  "
                    f"{nps:>7} nps  best {pv_san}",
                    file=sys.stderr,
                )

            if abs(best_score) > MATE - 1000:
                break
            if elapsed > self.time_limit * 0.5:
                break

        # Final safety net
        if best_move not in legal:
            best_move = legal[0]
        return best_move


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

HELP_TEXT = """\
Commands:
  <move>     Play a move (SAN like "Nf3", "exd5", "O-O", or UCI like "g1f3").
  board      Print the current board.
  fen        Print the FEN of the current position.
  moves      List your legal moves in SAN.
  undo       Undo the last full move pair (your move + bot reply).
  resign     Resign the game.
  help       Show this help.
  quit       Exit.
"""


def parse_user_move(board: chess.variant.AtomicBoard, text: str) -> Optional[chess.Move]:
    text = text.strip()
    try:
        return board.parse_san(text)
    except Exception:
        pass
    try:
        mv = chess.Move.from_uci(text)
        if mv in board.legal_moves:
            return mv
    except ValueError:
        pass
    return None


def print_board(board: chess.variant.AtomicBoard, human_color: chess.Color) -> None:
    rendered = board.unicode(borders=True, empty_square="·")
    if human_color == chess.BLACK:
        rendered = "\n".join(reversed(rendered.splitlines()))
    print(rendered)


def game_over_message(board: chess.variant.AtomicBoard, human_color: chess.Color) -> Optional[str]:
    if board.is_variant_loss():
        loser = board.turn
        if loser == human_color:
            return "💥  Your king exploded. The bot wins."
        return "💥  The bot's king exploded. You win!"
    if board.is_variant_win():
        winner = board.turn
        if winner == human_color:
            return "🏆  You win!"
        return "🏆  The bot wins."
    if (
        board.is_variant_draw()
        or board.is_insufficient_material()
        or board.is_fifty_moves()
        or board.is_repetition(3)
        or board.is_stalemate()
    ):
        return "½–½  Draw."
    if board.legal_moves.count() == 0:
        return "½–½  No legal moves — draw."
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description="Atomic Chess CLI bot.")
    ap.add_argument("--black", action="store_true", help="You play Black (bot moves first).")
    ap.add_argument("--time", type=float, default=5.0, help="Seconds per bot move (default 5).")
    ap.add_argument("--depth", type=int, default=0, help="Fixed search depth (overrides --time).")
    ap.add_argument("--fen", type=str, default=None, help="Start from a custom FEN.")
    ap.add_argument("--quiet", action="store_true", help="Suppress search info output.")
    args = ap.parse_args()

    human_color = chess.BLACK if args.black else chess.WHITE
    board = chess.variant.AtomicBoard(args.fen) if args.fen else chess.variant.AtomicBoard()

    if args.depth > 0:
        engine = Engine(time_limit=10**9, max_depth=args.depth)
        budget_str = f"depth {args.depth}"
    else:
        engine = Engine(time_limit=args.time, max_depth=64)
        budget_str = f"{args.time:.1f}s"

    print("Atomic Chess — you vs. the bot.")
    print(
        f"You are {'White' if human_color == chess.WHITE else 'Black'}. "
        f"Bot budget per move: {budget_str}."
    )
    print("Type 'help' for commands.\n")
    print_board(board, human_color)

    while True:
        msg = game_over_message(board, human_color)
        if msg:
            print(msg)
            return

        if board.turn == human_color:
            try:
                raw = input(
                    f"\n{'White' if board.turn == chess.WHITE else 'Black'} to move > "
                ).strip()
            except (EOFError, KeyboardInterrupt):
                print("\nbye.")
                return
            if not raw:
                continue
            cmd = raw.lower()
            if cmd in ("quit", "exit"):
                print("bye.")
                return
            if cmd == "help":
                print(HELP_TEXT)
                continue
            if cmd == "board":
                print_board(board, human_color)
                continue
            if cmd == "fen":
                print(board.fen())
                continue
            if cmd == "moves":
                print(", ".join(sorted(board.san(m) for m in board.legal_moves)))
                continue
            if cmd == "undo":
                if len(board.move_stack) >= 2:
                    board.pop()
                    board.pop()
                    print_board(board, human_color)
                elif len(board.move_stack) == 1:
                    board.pop()
                    print_board(board, human_color)
                else:
                    print("Nothing to undo.")
                continue
            if cmd == "resign":
                print("You resigned. Bot wins.")
                return

            move = parse_user_move(board, raw)
            if move is None or move not in board.legal_moves:
                print("Illegal or unparseable move. Try SAN (e.g. Nf3) or UCI (e.g. g1f3).")
                continue
            san = board.san(move)
            board.push(move)
            print(f"You played: {san}")
            print_board(board, human_color)
        else:
            print(f"\nBot is thinking ({budget_str})...")
            try:
                move = engine.choose_move(board, verbose=not args.quiet)
            except KeyboardInterrupt:
                print("\nInterrupted.")
                return
            san = board.san(move)
            board.push(move)
            print(f"Bot plays: {san}")
            print_board(board, human_color)


if __name__ == "__main__":
    main()






