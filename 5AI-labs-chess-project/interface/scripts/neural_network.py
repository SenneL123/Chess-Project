import torch
import torch.nn as nn

class ChessNet(nn.Module):
    def __init__(self):
        super(ChessNet, self).__init__()

        # Convolutional layers:
        # Herkennen patronen op het schaakbord
        self.conv_layers = nn.Sequential(
            nn.Conv2d(
                in_channels=13,
                out_channels=32,
                kernel_size=3,
                padding=1
            ),
            nn.ReLU(),

            nn.Conv2d(
                in_channels=32,
                out_channels=64,
                kernel_size=3,
                padding=1
            ),
            nn.ReLU()
        )

        # Fully connected layers
        # Zet herkende patronen om naar een evaluatie
        self.fc_layers = nn.Sequential(
            nn.Flatten(),

            nn.Linear(64*8*8, 256),
            nn.ReLU(),

            nn.Linear(256, 64),
            nn.ReLU(),

            nn.Linear(64, 1),

            # Evaluatie begrenzen tussen -1 en +1
            nn.Tanh()
        )
    def forward(self, x):
        x = self.conv_layers(x)
        x = self.fc_layers(x)

        return x
        