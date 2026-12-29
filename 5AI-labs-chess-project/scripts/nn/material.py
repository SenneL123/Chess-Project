# Just counting the pieces. Our network has to be better than this, so we use it to compare.
import chess

PIECE_VALUES = {chess.PAWN: 100, chess.KNIGHT: 320, chess.BISHOP: 330, chess.ROOK: 500, chess.QUEEN: 900}


# In centipawns: +100 means that white is 1 pawn ahead
def material_value(board):
    value = 0
    for piece, piece_value in PIECE_VALUES.items():
        white = len(board.pieces(piece, chess.WHITE))
        black = len(board.pieces(piece, chess.BLACK))
        value += piece_value * (white - black)
    return value
