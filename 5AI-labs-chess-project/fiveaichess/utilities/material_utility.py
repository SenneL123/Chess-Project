import chess

from fiveaichess.utilities.utility import Utility


"""
Materiaal-evaluatie in centipawns (1 pion = 100).

Conventie (zelfde als de basisklasse): positief = goed voor wit, negatief = goed voor zwart.
Eindtoestanden (mat / remise) worden NIET hier afgehandeld maar in de zoekfunctie van de agent,
want daar kennen we de diepte (sneller mat = beter).

Later uit te breiden: piece-square tables, mobiliteit, koningsveiligheid, spelfase, ...
"""
class MaterialUtility(Utility):

    PIECE_VALUES = {
        chess.PAWN: 100,
        chess.KNIGHT: 320,
        chess.BISHOP: 330,
        chess.ROOK: 500,
        chess.QUEEN: 900,
        chess.KING: 0,
    }

    def board_value(self, board: chess.Board) -> int:
        value = 0
        for piece_type, piece_value in self.PIECE_VALUES.items():
            n_white = len(board.pieces(piece_type, chess.WHITE))
            n_black = len(board.pieces(piece_type, chess.BLACK))
            value += piece_value * (n_white - n_black)
        return value
