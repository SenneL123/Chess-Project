import chess

def boardClassifier(board):
    """
    Classifies the current posotion of the board into one of 3 phases:
    opening, mid or end"""

    phase = 0
    phase += 1 if board.pieces(chess.PAWN, chess.WHITE).count() + board.pieces(chess.PAWN, chess.BLACK).count() > 12 else 0
    phase += 1 if board.pieces(chess.KNIGHT, chess.WHITE).count() + board.pieces(chess.KNIGHT, chess.BLACK).count() > 2 else 0
    phase += 1 if board.pieces(chess.BISHOP, chess.WHITE).count() + board.pieces(chess.BISHOP, chess.BLACK).count() > 2 else 0
    phase += 1 if board.pieces(chess.ROOK, chess.WHITE).count() + board.pieces(chess.ROOK, chess.BLACK).count() > 2 else 0
    phase += 1 if board.pieces(chess.QUEEN, chess.WHITE).count() + board.pieces(chess.QUEEN, chess.BLACK).count() > 0 else 0

    return "opening" if phase >= 4 else "mid" if phase >= 2 else "end"