
import chess

from fiveaichess.utilities.neural_network_utility import NeuralNetworkUtility

utility = NeuralNetworkUtility()

board = chess.Board()

print("Startpositie:")
print(board)

print("\nEvaluatie startpositie:", utility.board_value(board))

board.push_uci("e2e4")
board.push_uci("e7e5")
board.push_uci("g1f3")
board.push_uci("b8c6")

print("\nEvaluatie na enkele zetten:", utility.board_value(board))
