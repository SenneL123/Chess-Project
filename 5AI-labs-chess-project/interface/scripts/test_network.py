import torch
from neural_network import ChessNet

# Model aanmaken
model = ChessNet()

# Dummy input: 1 schaakpos
dummy_input = torch.randn(1, 13, 8, 8)

#Voorspelling:
prediction = model(dummy_input)

print("Prediction:", prediction)
print("Output shape:", prediction.shape)