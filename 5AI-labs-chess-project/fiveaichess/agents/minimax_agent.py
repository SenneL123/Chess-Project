import math
import time

import chess

from chess import Board, Move

from fiveaichess.agents.agent import Agent
from fiveaichess.utilities.utility import Utility


# Zelfde mat-score als in alphabeta_agent.py: + resterende diepte -> sneller mat = hogere score
MATE_SCORE = 100_000


"""
Gewone minimax-agent ZONDER snoeien, vaste zoekdiepte.

Doorzoekt ALLE zetten tot `depth` halve zetten diep (b^d posities, b ~ 30).
Dient als referentie/baseline: alfa-bèta moet exact dezelfde score geven met minder nodes.

Conventie: de utility geeft een score vanuit WIT.
  - Wit = MAX-speler (hoogste score), zwart = MIN-speler (laagste score).
"""
class MinimaxAgent(Agent):

    name = "Red Bull Engine"

    author = "Liam Joris & Senne"

    def __init__(self, utility: Utility, time_limit_move: float, depth: int = 3):
        super().__init__(utility, time_limit_move)
        self.depth = depth
        self.nodes = 0
        self.last_score = 0

    # Wortel: probeer elke zet, kies de beste voor de speler die aan zet is
    def calculate_move(self, board: Board, constraints: dict[str, int] = {}) -> Move:
        start_time = time.time()
        self.nodes = 0

        maximizing = board.turn == chess.WHITE
        best_move = None
        best_score = -math.inf if maximizing else math.inf

        for move in board.legal_moves:
            board.push(move)
            score = self.minimax(board, self.depth - 1, not maximizing)
            board.pop()

            if (maximizing and score > best_score) or (not maximizing and score < best_score):
                best_score, best_move = score, move

        self.last_score = best_score
        elapsed = time.time() - start_time
        print(f"info depth {self.depth} nodes {self.nodes} score cp {best_score} time {int(elapsed * 1000)}")
        return best_move

    # Recursie: minimax-waarde van `board` (vanuit wit) met nog `depth` halve zetten te gaan
    def minimax(self, board: Board, depth: int, maximizing: bool) -> float:
        self.nodes += 1

        # 1. Spel gedaan? (mat / remise)
        terminal = self.terminal_score(board, depth)
        if terminal is not None:
            return terminal

        # 2. Maximale diepte bereikt -> statische evaluatie
        if depth == 0:
            return self.utility.board_value(board)

        # 3. Alle kinderen bekijken
        if maximizing:
            best = -math.inf
            for move in board.legal_moves:
                board.push(move)
                best = max(best, self.minimax(board, depth - 1, False))
                board.pop()
        else:
            best = math.inf
            for move in board.legal_moves:
                board.push(move)
                best = min(best, self.minimax(board, depth - 1, True))
                board.pop()
        return best

    # Geeft None als het spel niet gedaan is, anders de score
    def terminal_score(self, board: Board, depth: int):
        if board.is_checkmate():
            # wie aan zet is, staat mat
            return -(MATE_SCORE + depth) if board.turn == chess.WHITE else (MATE_SCORE + depth)
        if board.is_stalemate() or board.is_insufficient_material() or board.is_fifty_moves() or board.is_repetition(3):
            return 0
        return None
