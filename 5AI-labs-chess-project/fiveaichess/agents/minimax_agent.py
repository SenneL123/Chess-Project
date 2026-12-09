import math
import time

import chess
from chess import Board, Move

from fiveaichess.agents.agent import Agent
from fiveaichess.utilities.utility import Utility


MATE_SCORE = 100_000

PIECE_VALUES = {
    chess.PAWN: 100,
    chess.KNIGHT: 320,
    chess.BISHOP: 330,
    chess.ROOK: 500,
    chess.QUEEN: 900,
    chess.KING: 20_000,
}


class MinimaxAgent(Agent):

    name = "Red Bull Engine"
    author = "Liam Joris & Senne"

    def __init__(
        self,
        utility: Utility,
        time_limit_move: float,
        depth: int = 3
    ):
        super().__init__(utility, time_limit_move)

        self.depth = depth
        self.nodes = 0
        self.last_score = 0
        self.last_time = 0
        self.last_nps = 0

    def move_priority(self, board: Board, move: Move) -> int:
        """Sorteer slagzetten (MVV-LVA) en promoties eerst voor maximale pruning."""
        score = 0
        if board.is_capture(move):
            victim = board.piece_at(move.to_square)
            attacker = board.piece_at(move.from_square)
            victim_val = PIECE_VALUES.get(victim.piece_type, 100) if victim else 100
            attacker_val = PIECE_VALUES.get(attacker.piece_type, 100) if attacker else 100
            score += 10 * victim_val - attacker_val
        if move.promotion:
            score += PIECE_VALUES.get(move.promotion, 0)
        return score

    def ordered_moves(self, board: Board) -> list[Move]:
        return sorted(
            board.legal_moves,
            key=lambda m: self.move_priority(board, m),
            reverse=True
        )

    def calculate_move(
        self,
        board: Board,
        constraints: dict[str, int] = {}
    ) -> Move:

        start_time = time.perf_counter()

        self.nodes = 0

        maximizing = board.turn == chess.WHITE
        alpha = -math.inf
        beta = math.inf

        best_move = None
        best_score = -math.inf if maximizing else math.inf

        for move in self.ordered_moves(board):

            board.push(move)

            score = self.minimax(
                board,
                self.depth - 1,
                alpha,
                beta,
                not maximizing
            )

            board.pop()

            if maximizing:
                if score > best_score or best_move is None:
                    best_score = score
                    best_move = move
                alpha = max(alpha, best_score)
            else:
                if score < best_score or best_move is None:
                    best_score = score
                    best_move = move
                beta = min(beta, best_score)

        elapsed = time.perf_counter() - start_time

        self.last_score = best_score
        self.last_time = elapsed
        self.last_nps = self.nodes / elapsed if elapsed > 0 else 0

        # UCI info: stdout
        print(
            f"info depth {self.depth} "
            f"nodes {self.nodes} "
            f"score cp {int(best_score)} "
            f"time {int(elapsed * 1000)} "
            f"nps {int(self.last_nps)}",
            flush=True
        )

        if hasattr(self.utility, "print_statistics"):
            self.utility.print_statistics()

        return best_move

    def quiescence(
        self,
        board: Board,
        alpha: float,
        beta: float,
        maximizing: bool,
        q_depth: int = 4
    ) -> float:
        """Rekent slagzetten aan het einde van de zoekdiepte uit tegen het horizon-effect."""
        self.nodes += 1

        terminal = self.terminal_score(board, 0)
        if terminal is not None:
            return terminal

        stand_pat = self.utility.board_value(board)

        if q_depth == 0:
            return stand_pat

        if maximizing:
            if stand_pat >= beta:
                return beta
            alpha = max(alpha, stand_pat)

            capture_moves = sorted(
                (m for m in board.legal_moves if board.is_capture(m)),
                key=lambda m: self.move_priority(board, m),
                reverse=True
            )
            for move in capture_moves:
                board.push(move)
                score = self.quiescence(board, alpha, beta, False, q_depth - 1)
                board.pop()

                alpha = max(alpha, score)
                if beta <= alpha:
                    break
            return alpha
        else:
            if stand_pat <= alpha:
                return alpha
            beta = min(beta, stand_pat)

            capture_moves = sorted(
                (m for m in board.legal_moves if board.is_capture(m)),
                key=lambda m: self.move_priority(board, m),
                reverse=True
            )
            for move in capture_moves:
                board.push(move)
                score = self.quiescence(board, alpha, beta, True, q_depth - 1)
                board.pop()

                beta = min(beta, score)
                if beta <= alpha:
                    break
            return beta

    def minimax(
        self,
        board: Board,
        depth: int,
        alpha: float,
        beta: float,
        maximizing: bool
    ) -> float:

        self.nodes += 1

        terminal = self.terminal_score(board, depth)

        if terminal is not None:
            return terminal

        if depth == 0:
            return self.quiescence(board, alpha, beta, maximizing)

        if maximizing:

            best = -math.inf

            for move in self.ordered_moves(board):

                board.push(move)

                score = self.minimax(
                    board,
                    depth - 1,
                    alpha,
                    beta,
                    False
                )

                board.pop()

                best = max(best, score)
                alpha = max(alpha, best)

                if beta <= alpha:
                    break

        else:

            best = math.inf

            for move in self.ordered_moves(board):

                board.push(move)

                score = self.minimax(
                    board,
                    depth - 1,
                    alpha,
                    beta,
                    True
                )

                board.pop()

                best = min(best, score)
                beta = min(beta, best)

                if beta <= alpha:
                    break

        return best

    def terminal_score(
        self,
        board: Board,
        depth: int
    ):

        if board.is_checkmate():

            if board.turn == chess.WHITE:
                return -(MATE_SCORE + depth)

            return MATE_SCORE + depth

        if (
            board.is_stalemate()
            or board.is_insufficient_material()
            or board.is_fifty_moves()
            or board.is_repetition(3)
        ):
            return 0

        return None