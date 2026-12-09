
import chess
from model_evaluator import ModelEvaluator


# Het echte getrainde model laden
evaluator = ModelEvaluator()

# Een echte schaakpositie aanmaken
board = chess.Board()

# Een reeks legale zetten uitvoeren
moves = ["e2e4", "e7e5", "g1f3", "b8c6"]

for move_uci in moves:
    move = chess.Move.from_uci(move_uci)

    if move not in board.legal_moves:
        raise ValueError(f"Ongeldige zet: {move_uci}")

    board.push(move)

# De positie evalueren met ons neurale netwerk
evaluation = evaluator.evaluate(board)

print("Schaakpositie:")
print(board)

print("\nFEN:", board.fen())
print("Evaluatie van ons neural network:", evaluation)
