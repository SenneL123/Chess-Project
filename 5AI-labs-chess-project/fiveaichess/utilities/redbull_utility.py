from pathlib import Path
import torch
import numpy as np

from fiveaichess.utilities import utility
from fiveaichess.utilities.board_input import board_to_input
from fiveaichess.utilities.redbull_net import RedBullNet
from fiveaichess.utilities.utility import Utility

MODEL_FILE = Path(__file__).resolve().parents[2] / "data" / "nn" / "chessnet_small.pth"
SCALE = 400

class RedBullUtility(Utility):
    def __init__(self):
        self.model = RedBullNet()
        self.model.load_state_dict(torch.load(MODEL_FILE))
        self.model.eval()
        self.model.fc_layers = self.model.fc_layers[:-1]

    def board_value(self, board):
        x = board_to_input(board)
        x = torch.from_numpy(x).unsqueeze_(0)
        with torch.no_grad():
            score = self.model(x)
        return score.item() * SCALE

    def board_values(self, boards):
        inputs = []
        for board in boards:
            inputs.append(board_to_input(board))
        x = torch.from_numpy(np.stack(inputs))
        with torch.no_grad():
            scores = self.model(x)
        scores = scores.flatten() * SCALE
        return scores.tolist()