# Step 3 for the neural network: the training. Same idea as in lab 2, but with regression.
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from fiveaichess.utilities.nn_input import fen_to_input
from fiveaichess.utilities.nn_model import ChessNetSmall

## PARAMETERS

random_seed = 42

epochs = 20
batch_size = 256
learning_rate = 1e-3
weight_decay = 1e-4                 # keeps the weights small, against overfitting

DATA = Path(__file__).resolve().parents[2] / "data" / "nn"
MODEL_FILE = DATA / "chessnet_small.pth"
PROGRESS_FILE = DATA / "train_progress.csv"


# Everything goes into memory once. That is a lot faster than converting the FENs again in every epoch
def load_set(df, set_name):
    subset = df[df["set"] == set_name]
    inputs = [fen_to_input(fen) for fen in subset["fen"]]
    data = torch.from_numpy(np.stack(inputs))
    targets = torch.tensor(subset["target"].to_numpy(), dtype=torch.float32).unsqueeze(1)
    return data, targets


def train_epoch(model, optimizer, criterion, data, targets):
    model.train()                   # dropout on
    # Shuffle all positions and cut them into batches, like the DataLoader did in lab 2
    for batch in torch.randperm(len(data)).split(batch_size):
        optimizer.zero_grad()                       # Zero the gradients
        outputs = model(data[batch].float())        # Forward pass through the model
        loss = criterion(outputs, targets[batch])   # Compute the loss
        loss.backward()                             # Backpropagate the gradients
        optimizer.step()                            # Update the model parameters


# Only measure, don't learn
@torch.no_grad()
def evaluate(model, criterion, data, targets):
    model.eval()                    # dropout off
    outputs = [model(batch.float()) for batch in data.split(1000)]
    return criterion(torch.cat(outputs), targets).item()


def main():
    torch.manual_seed(random_seed)

    ## DATA

    df = pd.read_csv(DATA / "labeled_positions.csv")
    train_data, train_targets = load_set(df, "train")
    valid_data, valid_targets = load_set(df, "valid")

    # For the training loss a part of the training set is enough
    part_data = train_data[:len(valid_data)]
    part_targets = train_targets[:len(valid_data)]

    ## MODEL DEFINITION

    model = ChessNetSmall()
    criterion = torch.nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    # Big steps in the beginning, small steps at the end. With a fixed learning rate our loss
    # kept jumping up and down.
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    ## TRAIN MODEL

    progress = []
    best_loss = float("inf")
    for epoch in range(1, epochs + 1):
        train_epoch(model, optimizer, criterion, train_data, train_targets)
        scheduler.step()

        train_loss = evaluate(model, criterion, part_data, part_targets)
        valid_loss = evaluate(model, criterion, valid_data, valid_targets)
        print(f"epoch {epoch}/{epochs}: train loss = {train_loss:.4f}, valid loss = {valid_loss:.4f}", flush=True)

        # Only keep the best epoch
        if valid_loss < best_loss:
            best_loss = valid_loss
            torch.save(model.state_dict(), MODEL_FILE)

        # Remember the loss of every epoch
        progress.append({"epoch": epoch, "train_loss": train_loss, "valid_loss": valid_loss})
        pd.DataFrame(progress).to_csv(PROGRESS_FILE, index=False)


if __name__ == "__main__":
    main()
