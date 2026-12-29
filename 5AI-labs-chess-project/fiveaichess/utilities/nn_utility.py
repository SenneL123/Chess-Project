from pathlib import Path

import chess
import numpy as np
import torch

from fiveaichess.utilities.nn_input import fen_to_input
from fiveaichess.utilities.nn_model import ChessNetSmall
from fiveaichess.utilities.utility import Utility

MODEL_FILE = Path(__file__).resolve().parents[2] / "data" / "nn" / "chessnet_small.pth"


# Our neural network as evaluation. In centipawns: +100 means that white is 1 pawn ahead.
class NNUtility(Utility):

    SCALE = 400

    def __init__(self):
        torch.set_num_threads(1)        # for a few boards at a time, 1 thread is the fastest
        self.model = ChessNetSmall()
        self.model.load_state_dict(torch.load(MODEL_FILE, map_location="cpu", weights_only=True))
        self.model.eval()               # no dropout

        # The network learned tanh(cp / 400). To get cp back we need the number before that tanh,
        # so we just remove the last layer and multiply by 400.
        self.model.fc_layers = self.model.fc_layers[:-1]

    def board_value(self, board: chess.Board):
        scores = self.evaluate_batch([fen_to_input(board.fen())])
        return scores[0]

    # Scores of a whole list of positions at once
    def evaluate_batch(self, inputs):
        data = torch.from_numpy(np.stack(inputs)).float()
        with torch.inference_mode():
            outputs = self.model(data).flatten()
        return (self.SCALE * outputs).tolist()
