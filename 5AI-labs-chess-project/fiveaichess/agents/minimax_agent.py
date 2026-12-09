
import math
import time

import chess
from chess import Board, Move

from fiveaichess.agents.agent import Agent
from fiveaichess.utilities.utility import Utility


MATE_SCORE = 100_000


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

    def calculate_move(
        self,
        board: Board,
        constraints: dict[str, int] = {}
    ) -> Move:

        start_time = time.perf_counter()

        self.nodes = 0

        maximizing = board.turn == chess.WHITE

        best_move = None
        best_score = -math.inf if maximizing else math.inf

        for move in board.legal_moves:

            board.push(move)

            score = self.minimax(
                board,
                self.depth - 1,
                not maximizing
            )

            board.pop()

            if (
                maximizing and score > best_score
            ) or (
                not maximizing and score < best_score
            ):
                best_score = score
                best_move = move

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

    def minimax(
        self,
        board: Board,
        depth: int,
        maximizing: bool
    ) -> float:

        self.nodes += 1

        terminal = self.terminal_score(board, depth)

        if terminal is not None:
            return terminal

        if depth == 0:
            return self.utility.board_value(board)

        if maximizing:

            best = -math.inf

            for move in board.legal_moves:

                board.push(move)

                score = self.minimax(
                    board,
                    depth - 1,
                    False
                )

                board.pop()

                best = max(best, score)

        else:

            best = math.inf

            for move in board.legal_moves:

                board.push(move)

                score = self.minimax(
                    board,
                    depth - 1,
                    True
                )

                board.pop()

                best = min(best, score)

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
