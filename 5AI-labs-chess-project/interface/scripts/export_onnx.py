
import sys
from pathlib import Path

import torch

# Projectmap
BASE_DIR = Path(__file__).resolve().parents[2]

# Neural network importeren
FIVEAICHESS_DIR = BASE_DIR / "fiveaichess"
sys.path.insert(0, str(FIVEAICHESS_DIR))

from neural_network import ChessNet

# Bestandslocaties
MODEL_PATH = BASE_DIR / "data" / "chessnet.pth"
ONNX_PATH = BASE_DIR / "data" / "chessnet.onnx"


def export_model():
    # Netwerk aanmaken
    model = ChessNet()

    # Getrainde gewichten laden
    model.load_state_dict(
        torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
    )

    model.eval()

    # Voorbeeldinput: 1 schaakbord met 13 kanalen
    dummy_input = torch.randn(1, 13, 8, 8)

    # Exporteren naar ONNX
    torch.onnx.export(
        model,
        dummy_input,
        ONNX_PATH,
        input_names=["board"],
        output_names=["evaluation"],
        opset_version=18,
        dynamo=False
    )

    print("ONNX export voltooid!")
    print("Opgeslagen op:", ONNX_PATH)


if __name__ == "__main__":
    export_model()
