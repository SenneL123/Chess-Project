import chess
import numpy as np
from material_utility import MaterialUtility
from fiveaichess.utilities.utility import Utility

def fen_to_tensor(fen: str) -> np.ndarray:
    board = chess.Board(fen)
    tensor = np.zeros((18, 8, 8), dtype = np.float32)

    piece_map = {
        chess.PAWN: 0,
        chess.KNIGHT: 1,
        chess.BISHOP: 2,
        chess.ROOK: 3,
        chess.QUEEN: 4,
        chess.KING: 5,
        }

    for square, piece in board.piece_map().items():
        rank = chess.square_rank(square) # 0 tot 7 rijen
        file = chess.square_file(square) # 0 tot 7 kolommen
        channel = piece_map[piece.piece_type] + (0 if piece.color == chess.WHITE else 6)
        tensor[channel, rank, file] = 1.0

    # Channel 12: turn (1.0 for White, 0.0 for Black)
    if board.turn == chess.WHITE:
        tensor[12, :, :] = 1.0

    if board.has_kingside_castling_rights(chess.WHITE):
        tensor[13, :, :] = 1.0
    if board.has_queenside_castling_rights(chess.WHITE):
        tensor[14, :, :] = 1.0
    if board.has_kingside_castling_rights(chess.BLACK):
        tensor[15, :, :] = 1.0
    if board.has_queenside_castling_rights(chess.BLACK):
        tensor[16, :, :] = 1.0

    # Channel 17 
    if board.ep_square is not None:
        ep_rank = chess.square_rank(board.ep_square)
        ep_file = chess.square_file(board.ep_square)
        tensor[17, ep_rank, ep_file] = 1.0

    return tensor
    
class NeuralNetworkUtility(Utility):
    def __init__(self) -> None:
        super().__init__()
        self.model = CNNNeuralNetwork()
    
    def board_value(self, board: Board) -> int:  
        tensor = fen_to_tensor(str(board))
        score = self.model.predict(tensor)
        return int(score)