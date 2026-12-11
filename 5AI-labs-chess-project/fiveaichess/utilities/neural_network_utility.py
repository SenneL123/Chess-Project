from pathlib import Path
import sys
import time

import chess
import torch

from fiveaichess.utilities.utility import Utility


# Projectpaden bepalen
BASE_DIR = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = BASE_DIR / "interface" / "scripts"
MODEL_PATH = BASE_DIR / "data" / "chessnet.pth"

# neural_network.py staat in interface/scripts
sys.path.insert(0, str(SCRIPTS_DIR))

from neural_network import ChessNet

PIECE_VALUES = {
    chess.PAWN: 100,
    chess.KNIGHT: 320,
    chess.BISHOP: 330,
    chess.ROOK: 500,
    chess.QUEEN: 900,
    chess.KING: 0,
}

PIECE_CHANNELS = {
    (chess.PAWN, chess.WHITE): 0,
    (chess.KNIGHT, chess.WHITE): 1,
    (chess.BISHOP, chess.WHITE): 2,
    (chess.ROOK, chess.WHITE): 3,
    (chess.QUEEN, chess.WHITE): 4,
    (chess.KING, chess.WHITE): 5,
    (chess.PAWN, chess.BLACK): 6,
    (chess.KNIGHT, chess.BLACK): 7,
    (chess.BISHOP, chess.BLACK): 8,
    (chess.ROOK, chess.BLACK): 9,
    (chess.QUEEN, chess.BLACK): 10,
    (chess.KING, chess.BLACK): 11,
}


class NeuralNetworkUtility(Utility):

    def __init__(self, nn_weight: float = 0.65):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.nn_weight = nn_weight
        self.eval_cache: dict[str, float] = {}

        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Neural network model niet gevonden: {MODEL_PATH}"
            )

        self.model = ChessNet().to(self.device)

        state_dict = torch.load(
            MODEL_PATH,
            map_location=self.device,
            weights_only=True
        )

        self.model.load_state_dict(state_dict)
        self.model.eval()

        # Statistieken
        self.evaluations = 0
        self.cache_hits = 0
        self.total_inference_time = 0.0

        print(
            f"Neural network geladen op {self.device}: {MODEL_PATH}",
            file=sys.stderr,
            flush=True
        )

    def material_score(self, board: chess.Board) -> float:
        """Berekent het klassieke materiaalverschil vanuit wit gezien."""
        score = 0
        for piece in board.piece_map().values():
            val = PIECE_VALUES[piece.piece_type]
            score += val if piece.color == chess.WHITE else -val
        return float(score)

    def encode_board(self, board: chess.Board) -> torch.Tensor:
        board_tensor = torch.zeros(
            (13, 8, 8),
            dtype=torch.float32
        )

        for square, piece in board.piece_map().items():
            row = 7 - chess.square_rank(square)
            col = chess.square_file(square)
            channel = PIECE_CHANNELS[(piece.piece_type, piece.color)]
            board_tensor[channel, row, col] = 1.0

        # Side-to-move kanaal
        if board.turn == chess.WHITE:
            board_tensor[12, :, :] = 1.0

        return board_tensor.unsqueeze(0)

    def board_value(self, board: chess.Board) -> float:
        # Cache op bordstelling + speler aan zet (negeert zet-tellers)
        cache_key = board.board_fen() + (" w" if board.turn == chess.WHITE else " b")
        if cache_key in self.eval_cache:
            self.cache_hits += 1
            return self.eval_cache[cache_key]

        input_tensor = self.encode_board(board).to(self.device)

        start_time = time.perf_counter()

        with torch.inference_mode():
            prediction = self.model(input_tensor)

        elapsed = time.perf_counter() - start_time

        self.evaluations += 1
        self.total_inference_time += elapsed

        nn_cp = prediction.item() * 1000.0
        mat_cp = self.material_score(board)

        # Combineer neuraal netwerk met materiaalbalans tegen blunders
        value = self.nn_weight * nn_cp + (1.0 - self.nn_weight) * mat_cp

        # Voorkom oneindige geheugengroei tijdens lange wedstrijden
        if len(self.eval_cache) > 100_000:
            self.eval_cache.clear()
        self.eval_cache[cache_key] = value

        return value

    def print_statistics(self):
        average_time = (
            self.total_inference_time / self.evaluations
            if self.evaluations > 0
            else 0
        )

        print(
            "\n--- Neural Network Statistics ---",
            file=sys.stderr
        )
        print(
            f"Total evaluations: {self.evaluations} (Cache hits: {self.cache_hits})",
            file=sys.stderr
        )
        print(
            f"Total inference time: {self.total_inference_time * 1000:.3f} ms",
            file=sys.stderr
        )
        print(
            f"Average inference time: {average_time * 1000:.3f} ms",
            file=sys.stderr
        )
        print(
            "---------------------------------\n",
            file=sys.stderr,
            flush=True
        )