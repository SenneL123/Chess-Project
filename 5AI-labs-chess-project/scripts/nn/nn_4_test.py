# Step 4 for the neural network: test it on positions it has never seen.
# We compare it with just counting the pieces. Stockfish has the right answers.
import time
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


# 1. Loss (MSE) of both methods, for all positions and per phase of the game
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


# 2. Does it know which colour is better? Only when the difference is at least 1 pawn.
# With equal material, material can't choose a colour, so that counts as wrong.
def print_right_colour(df):
    clear = df[df["cp"].abs() >= 100]
    print(f"\n2. Right colour is better, on {len(clear):,} positions with a difference of at least 1 pawn")
    for method in ["material", "our network"]:
        right = np.sign(clear[method]) == np.sign(clear["cp"])
        print(f"   {method:14s} {right.mean() * 100:.1f} %")


# 3. Average time in microseconds for 1 board
def measure_time(function, boards):
    for board in boards[:100]:      # the first ones are always slower, so we don't count them
        function(board)
    start = time.perf_counter()
    for board in boards:
        function(board)
    seconds = time.perf_counter() - start
    return seconds / len(boards) * 1_000_000


def main():
    df = pd.read_csv(DATA / "labeled_positions.csv")
    df = df[df["set"] == "test"].copy()
    boards = [chess.Board(fen) for fen in df["fen"]]
    model = load_model()

    # Put both predictions next to the answer of Stockfish
    df["material"] = predict_material(boards)
    df["our network"] = predict_network(model, df["fen"])

    table = make_loss_table(df)
    print(f"1. Loss (MSE) on {len(df):,} test positions")
    print(table.round(3).to_string(index=False))

    print_right_colour(df)

    # 1 board at a time and with 1 thread, like in the engine
    torch.set_num_threads(1)

    @torch.inference_mode()
    def network_value(board):
        data = torch.from_numpy(fen_to_input(board.fen())).float().unsqueeze(0)
        return model(data).item()

    print("\n3. Time to evaluate 1 position")
    print(f"   material       {measure_time(material_value, boards[:2000]):.0f} microseconds")
    print(f"   our network    {measure_time(network_value, boards[:2000]):.0f} microseconds")


if __name__ == "__main__":
    main()
