import sys
from pathlib import Path
import torch
import torch.nn as nn
import torch.optim as optim
from prepare_data import create_data_loaders
from neural_network import ChessNet

#Paden
BASE_DIR = Path(__file__).resolve().parents[2]

# prepare_data.py staat in interface/scripts
SCRIPTS_DIR = BASE_DIR / "interface" / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

#instellingen
epochs = 50
learning_rate = 0.001

MODEL_DIR = BASE_DIR / "data"
MODEL_PATH = MODEL_DIR / "chessnet.pth"

def train():
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Device: {device}")

    #Trainings- en testdata laden
    train_loader, test_loader = create_data_loaders()

    print("Training batches:", len(train_loader))
    print("Testing batches:", len(test_loader))

    # Neuraal netwerk aanmaken
    model = ChessNet().to(device)

    #Loss functie
    loss_functie = nn.MSELoss()

    #Optimizer
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    #traning
    for epoch in range(epochs):
        model.train()   
        total_training_loss = 0.0

        for boards, targets in train_loader:
            boards = boards.to(device)
            targets = targets.to(device)

            #Oude gradients verwijderen
            optimizer.zero_grad()

            #voorspellingen
            predictions = model(boards)

            #Loss berekenen
            loss = loss_functie(predictions, targets)

            #Gradients berekenen
            loss.backward()

            # Gewichten aanpassen
            optimizer.step()

            total_training_loss += loss.item() * boards.size(0)

        average_train_loss = (
            total_training_loss / len(train_loader.sampler)
        )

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

        average_test_loss = (
            total_test_loss / len(test_loader.sampler)
        )

        print(
            f"Epoch [{epoch + 1}/{epochs}] "
            f"Training Loss: {average_train_loss:.6f} "
            f"Testing Loss: {average_test_loss:.6f}"
        )

    # Model opslaan
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    torch.save(model.state_dict(), MODEL_PATH)

    print("\nTraining voltooid!")
    print("Model opgeslagen op:", MODEL_PATH)


if __name__ == "__main__":
    train()
