import chess
import numpy as np

def board_to_input(board):
    boards = np.zeros((13, 8, 8), dtype=np.float32)
    for square, piece in board.piece_map().items():
        row = 7 - chess.square_rank(square)
        column = chess.square_file(square)
        if piece.color == chess.WHITE:
            layer = piece.piece_type -1
        else:
            layer = piece.piece_type -1 + 6
        boards[layer, row, column] = 1
    if board.turn == chess.WHITE:
        boards[12] = 1
    return boards

