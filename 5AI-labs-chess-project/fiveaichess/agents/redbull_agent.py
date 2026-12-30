import chess
from chess import Board, Move

from fiveaichess.agents.agent import Agent

class RedBull(Agent):

    name = "RedBull"
    author = "Liam and Senne"

    def calculate_move(self, board: Board, constraints: dict[str, int] = {}):
        if board.turn == chess.WHITE:
            sign = 1
        else:
            sign = -1

        best_move = None
        best_score = float('-inf')
        list_moves = list(board.legal_moves)  # list of the moves

        for move in list_moves:
            board.push(move)
            evaluated_move = self.utility.board_value(board)
            if evaluated_move*sign > best_score:
                best_score = evaluated_move*sign
                best_move = move
            board.pop()

        return best_move



