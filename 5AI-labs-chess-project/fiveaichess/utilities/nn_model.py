import torch
import torch.nn as nn


# A small CNN that gives a position a score between -1 (black wins) and 1 (white wins).
# It started as Senne's first network, but with fewer filters and neurons at the end:
# 97 393 weights instead of 1 124 865. On the same data it was just as good, and it is faster.
class ChessNetSmall(nn.Module):
    def __init__(self):
        super().__init__()

        # First look for patterns on the board, with filters of 3 x 3 squares
        self.conv_layers = nn.Sequential(
            nn.Conv2d(13, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),

            nn.Conv2d(64, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
        )

        # Then combine those patterns into 1 number, with normal layers like in lab 2
        self.fc_layers = nn.Sequential(
            nn.Flatten(),                 # 16 filters x 64 squares = 1024 numbers
            nn.Dropout(0.3),
            nn.Linear(16 * 8 * 8, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Tanh(),
        )

    def forward(self, x: torch.Tensor):
        return self.fc_layers(self.conv_layers(x))
