import sys
from pathlib import Path
import torch
import torch.nn as nn
import torch.optim as optim

# 1. Eerst paden instellen vóór je eigen modules importeert
BASE_DIR = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = BASE_DIR / "interface" / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

from prepare_data import create_data_loaders
from neural_network import ChessNet

# Instellingen
epochs = 50
learning_rate = 0.0003
weight_decay = 1e-4  # Helpt tegen overfitting

MODEL_DIR = BASE_DIR / "data"
MODEL_PATH = MODEL_DIR / "chessnet.pth"

def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Trainings- en testdata laden
    train_loader, test_loader = create_data_loaders()
    print("Training batches:", len(train_loader))
    print("Testing batches:", len(test_loader))

    # Neuraal netwerk, loss en optimizer aanmaken
    model = ChessNet().to(device)
    loss_functie = nn.MSELoss()
    optimizer = optim.Adam(
        model.parameters(), 
        lr=learning_rate, 
        weight_decay=weight_decay
    )

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    best_test_loss = float("inf")

    # Training
    for epoch in range(epochs):
        model.train()
        total_training_loss = 0.0

        for boards, targets in train_loader:
            boards = boards.to(device)
            targets = targets.to(device)

            optimizer.zero_grad()
            predictions = model(boards)
            loss = loss_functie(predictions, targets)
            loss.backward()
            optimizer.step()

            total_training_loss += loss.item() * boards.size(0)

        average_train_loss = total_training_loss / len(train_loader.sampler)

        # Testen
        model.eval()
        total_test_loss = 0.0

        with torch.no_grad():
            for boards, targets in test_loader:
                boards = boards.to(device)
                targets = targets.to(device)

                predictions = model(boards)
                loss = loss_functie(predictions, targets)

                total_test_loss += loss.item() * boards.size(0)

        average_test_loss = total_test_loss / len(test_loader.sampler)

        # 2. Alleen opslaan als de testing loss verbetert
        saved_msg = ""
        if average_test_loss < best_test_loss:
            best_test_loss = average_test_loss
            torch.save(model.state_dict(), MODEL_PATH)
            saved_msg = "  <-- Nieuw beste model opgeslagen!"

        print(
            f"Epoch [{epoch + 1}/{epochs}] "
            f"Training Loss: {average_train_loss:.6f} "
            f"Testing Loss: {average_test_loss:.6f}"
            f"{saved_msg}"
        )

    print(f"\nTraining voltooid! Beste Testing Loss: {best_test_loss:.6f}")
    print("Beste model staat op:", MODEL_PATH)

if __name__ == "__main__":
    train()