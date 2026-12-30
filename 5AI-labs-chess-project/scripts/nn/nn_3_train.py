# Step 3 for the neural network: the training. Same idea as in lab 2, but with regression.
import time
from pathlib import Path

import chess
import numpy as np
import pandas as pd
import torch

from fiveaichess.utilities.nn_input import fen_to_input
from fiveaichess.utilities.nn_model import ChessNetSmall
from material import material_value

## PARAMETERS

random_seed = 42

epochs = 20
batch_size = 256
learning_rate = 1e-3
weight_decay = 1e-4                 # keeps the weights small, against overfitting

# The graphics card (GPU) is a lot faster, but not every computer has one
device = "cuda" if torch.cuda.is_available() else "cpu"

DATA = Path(__file__).resolve().parents[2] / "data" / "nn"
MODEL_FILE = DATA / "chessnet_small.pth"
PROGRESS_FILE = DATA / "train_progress.csv"


# Everything goes into memory once. That is a lot faster than converting the FENs again in every epoch
def load_set(df, set_name):
    subset = df[df["set"] == set_name]
    inputs = np.zeros((len(subset), 13, 8, 8), dtype=np.uint8)
    for i, fen in enumerate(subset["fen"]):
        inputs[i] = fen_to_input(fen)
    data = torch.from_numpy(inputs)
    targets = torch.tensor(subset["target"].to_numpy(), dtype=torch.float32).unsqueeze(1)
    return data, targets


def train_epoch(model, optimizer, criterion, data, targets):
    model.train()                   # dropout on
    # Shuffle all positions and cut them into batches, like the DataLoader did in lab 2
    for batch in torch.randperm(len(data)).split(batch_size):
        optimizer.zero_grad()                       # Zero the gradients
        batch_data = data[batch].to(device).float()
        batch_targets = targets[batch].to(device)
        outputs = model(batch_data)                 # Forward pass through the model
        loss = criterion(outputs, batch_targets)    # Compute the loss
        loss.backward()                             # Backpropagate the gradients
        optimizer.step()                            # Update the model parameters


# Only measure, don't learn
@torch.no_grad()
def evaluate(model, criterion, data, targets):
    model.eval()                    # dropout off
    outputs = [model(batch.to(device).float()).cpu() for batch in data.split(1000)]
    return criterion(torch.cat(outputs), targets).item()


# What is the loss if you only count the pieces? The network has to do better than this
def material_loss(df):
    valid = df[df["set"] == "valid"]
    values = np.array([material_value(chess.Board(fen)) for fen in valid["fen"]])
    errors = np.tanh(values / 400) - valid["target"]
    return (errors ** 2).mean()


def main():
    torch.manual_seed(random_seed)

    ## DATA

    print("Converting positions...")
    df = pd.read_csv(DATA / "labeled_positions.csv")
    train_data, train_targets = load_set(df, "train")
    valid_data, valid_targets = load_set(df, "valid")
    material = material_loss(df)
    print(f"{len(train_data):,} training positions, {len(valid_data):,} validation positions")
    print(f"Baseline: material only has a loss of {material:.3f} on the validation set\n")

    # For the training loss a part of the training set is enough
    part_data = train_data[:len(valid_data)]
    part_targets = train_targets[:len(valid_data)]

    ## MODEL DEFINITION

    print("Training on:", device)
    model = ChessNetSmall().to(device)
    criterion = torch.nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    # Big steps in the beginning, small steps at the end. With a fixed learning rate our loss
    # kept jumping up and down.
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    ## TRAIN MODEL

    progress = []
    best_loss = float("inf")
    for epoch in range(1, epochs + 1):
        start = time.time()
        train_epoch(model, optimizer, criterion, train_data, train_targets)
        scheduler.step()

        train_loss = evaluate(model, criterion, part_data, part_targets)
        valid_loss = evaluate(model, criterion, valid_data, valid_targets)
        seconds = time.time() - start
        print(f"train epoch [{epoch}/{epochs}]: train loss = {train_loss:.4f}, "
              f"valid loss = {valid_loss:.4f}, {seconds:.0f} s", flush=True)

        # Only keep the best epoch
        if valid_loss < best_loss:
            best_loss = valid_loss
            torch.save(model.state_dict(), MODEL_FILE)
            print("  best so far, saved")

        # Remember the loss of every epoch
        progress.append({"epoch": epoch, "train_loss": train_loss, "valid_loss": valid_loss})
        pd.DataFrame(progress).to_csv(PROGRESS_FILE, index=False)

    print(f"\nDone. Best valid loss = {best_loss:.4f} (material only: {material:.4f})")
    print("Saved in:", MODEL_FILE)


if __name__ == "__main__":
    main()
