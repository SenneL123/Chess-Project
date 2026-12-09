
import sys
from pathlib import Path

import chess
import torch

# Projectpaden
BASE_DIR = Path(__file__).resolve().parents[2]
MODEL_PATH = BASE_DIR / "data" / "chessnet.pth"

# neural_network.py staat in dezelfde map
sys.path.insert(0, str(Path(__file__).resolve().parent))

from neural_network import ChessNet


class ModelEvaluator:

    def __init__(self):
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Model niet gevonden: {MODEL_PATH}"
            )

        self.device = torch.device("cpu")

        self.model = ChessNet().to(self.device)

        weights = torch.load(
            MODEL_PATH,
            map_location=self.device,
            weights_only=True
        )

        self.model.load_state_dict(weights)
        self.model.eval()

    def fen_to_tensor(self, board):
        tensor = torch.zeros((13, 8, 8), dtype=torch.float32)

        piece_channels = {
            (chess.WHITE, chess.PAWN): 0,
            (chess.WHITE, chess.KNIGHT): 1,
            (chess.WHITE, chess.BISHOP): 2,
            (chess.WHITE, chess.ROOK): 3,
            (chess.WHITE, chess.QUEEN): 4,
            (chess.WHITE, chess.KING): 5,
            (chess.BLACK, chess.PAWN): 6,
            (chess.BLACK, chess.KNIGHT): 7,
            (chess.BLACK, chess.BISHOP): 8,
            (chess.BLACK, chess.ROOK): 9,
            (chess.BLACK, chess.QUEEN): 10,
            (chess.BLACK, chess.KING): 11,
        }

        for square, piece in board.piece_map().items():
            row = 7 - chess.square_rank(square)
            col = chess.square_file(square)

            channel = piece_channels[
                (piece.color, piece.piece_type)
            ]

            tensor[channel, row, col] = 1.0

        if board.turn == chess.WHITE:
            tensor[12, :, :] = 1.0

        return tensor.unsqueeze(0).to(self.device)

    def evaluate(self, board):
        board_tensor = self.fen_to_tensor(board)

        with torch.inference_mode():
            prediction = self.model(board_tensor)

        return prediction.item()
