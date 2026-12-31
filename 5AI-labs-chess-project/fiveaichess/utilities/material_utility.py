import chess
from chess import Board

from fiveaichess.utilities.utility import Utility

PIECE_VALUES = {
    chess.PAWN: 100,
    chess.KNIGHT: 300,
    chess.BISHOP: 350,
    chess.QUEEN: 900,
    chess.ROOK: 500,
    chess.KING: 0,
}

class MaterialUtility(Utility):

    def board_value(self, board: Board):
        score = 0
        for piece in board.piece_map().values():
            if piece.color == chess.WHITE:
                score += PIECE_VALUES[piece.piece_type]
            else:
                score -= PIECE_VALUES[piece.piece_type]
        return score

    def board_values(self, boards):
        scores = []
        for board in boards:
            scores.append(self.board_value(board))
        return scores