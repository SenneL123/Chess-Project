import random

from chess import Board, Move

from fiveaichess.agents.agent import Agent

class RedBull(Agent):

    name = "RedBull"
    author = "Liam and Senne"

    def calculate_move(self, board: Board, constraints: dict[str, int] = {}):
        list_moves = list(board.legal_moves) #list of the moves
        return random.choice(list_moves)

