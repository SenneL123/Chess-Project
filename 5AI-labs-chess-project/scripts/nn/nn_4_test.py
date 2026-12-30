# Step 4 for the neural network: test it on positions it has never seen.
# We compare it with just counting the pieces. Stockfish has the right answers.
from pathlib import Path

import chess
import numpy as np
import pandas as pd
import torch

from fiveaichess.utilities.nn_input import fen_to_input
from fiveaichess.utilities.nn_model import ChessNetSmall
from material import material_value

DATA = Path(__file__).resolve().parents[2] / "data" / "nn"


def load_model():
    model = ChessNetSmall()
    model.load_state_dict(torch.load(DATA / "chessnet_small.pth", map_location="cpu", weights_only=True))
    model.eval()                    # no dropout
    return model


# The score of our network for a list of positions
@torch.no_grad()
def predict_network(model, fens):
    inputs = [fen_to_input(fen) for fen in fens]
    data = torch.from_numpy(np.stack(inputs))
    outputs = [model(batch.float()) for batch in data.split(1000)]
    return torch.cat(outputs).squeeze(1).numpy()


# The same, but only by counting the pieces
def predict_material(boards):
    values = np.array([material_value(board) for board in boards])
    return np.tanh(values / 400)


# Loss (MSE) of both methods, for all positions and per phase of the game
def make_loss_table(df):
    phases = {
        "all": df,
        "0-6 pieces": df[df["pieces"] <= 6],
        "7-11 pieces": df[(df["pieces"] >= 7) & (df["pieces"] <= 11)],
        "12+ pieces": df[df["pieces"] >= 12],
    }
    rows = []
    for name, part in phases.items():
        rows.append({
            "phase": name,
            "count": len(part),
            "material": ((part["material"] - part["target"]) ** 2).mean(),
            "our network": ((part["our network"] - part["target"]) ** 2).mean(),
        })
    return pd.DataFrame(rows)


def main():
    df = pd.read_csv(DATA / "labeled_positions.csv")
    df = df[df["set"] == "test"].copy()
    boards = [chess.Board(fen) for fen in df["fen"]]
    model = load_model()

    # Put both predictions next to the answer of Stockfish
    df["material"] = predict_material(boards)
    df["our network"] = predict_network(model, df["fen"])

    table = make_loss_table(df)
    print(f"Loss (MSE) on {len(df):,} test positions")
    print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
