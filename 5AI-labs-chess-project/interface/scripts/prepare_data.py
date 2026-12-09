import chess
import numpy as np
import pandas as pd
import torch

from pathlib import Path
from torch.utils.data import Dataset, DataLoader
from torch.utils.data import Subset

# Paden
BASE_DIR = Path(__file__).resolve().parents[2]

CSV_PATH = BASE_DIR / "data" / "chess_positions_evaluated.csv"

BATCH_SIZE = 64
TEST_RATIO = 0.2
RANDOM_SEED = 42


def fen_to_tensors(fen):
    board = chess.Board(fen)

    # 13 kanalen: 12 voor stukken + 1 voor wie aan zet is
    tensor = np.zeros((13, 8, 8), dtype=np.float32)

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

        channel = piece_channels[(piece.color, piece.piece_type)]

        tensor[channel, row, col] = 1.0

    # Kanaal 12: 1 als wit aan zet is, anders 0
    if board.turn == chess.WHITE:
        tensor[12, :, :] = 1.0

    return torch.tensor(tensor)


class ChessDataset(Dataset):

    def __init__(self, csv_path):
        self.df = pd.read_csv(csv_path)

        self.df = self.df.dropna(subset=["fen", "target"])

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):
        row = self.df.iloc[index]

        fen = row["fen"]
        target = float(row["target"])

        board_tensor = fen_to_tensors(fen)

        target_tensor = torch.tensor(
            [target],
            dtype=torch.float32
        )

        return board_tensor, target_tensor


def create_data_loaders():

    dataset = ChessDataset(CSV_PATH)

    game_numbers = dataset.df["game_number"].unique()

    rng = np.random.default_rng(RANDOM_SEED)
    rng.shuffle(game_numbers)

    split_index = int((1 - TEST_RATIO) * len(game_numbers))

    train_games = set(game_numbers[:split_index])
    test_games = set(game_numbers[split_index:])

    train_indices = [
        i for i, game_number in enumerate(dataset.df["game_number"])
        if game_number in train_games
    ]

    test_indices = [
        i for i, game_number in enumerate(dataset.df["game_number"])
        if game_number in test_games
    ]

    train_dataset = Subset(dataset, train_indices)
    test_dataset = Subset(dataset, test_indices)

    print(f"Geladen rijen: {len(dataset):,} uit {len(game_numbers):,} unieke games")

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        pin_memory=True
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        pin_memory=True
    )

    return train_loader, test_loader


if __name__ == "__main__":

    train_loader, test_loader = create_data_loaders()

    print("Training batches:", len(train_loader))
    print("Testing batches:", len(test_loader))

    x, y = next(iter(train_loader))

    print("Input shape:", x.shape)
    print("Target shape:", y.shape)