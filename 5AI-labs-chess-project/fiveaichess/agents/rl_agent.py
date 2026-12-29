import json
import time
from pathlib import Path

import chess
import numpy as np

from chess import Board, Move

from fiveaichess.agents.agent import Agent
from fiveaichess.utilities.nn_input import fen_to_input
from fiveaichess.utilities.nn_utility import NNUtility


WEIGHTS_FILE = Path(__file__).resolve().parents[2] / "data" / "rl" / "rl_weights.json"

MATE_SCORE = 100_000
MAX_LENGTH = 8          # we never search a line further than 8 plies
DISCOUNT = 0.98         # gamma. We first tried 1, but then the weights exploded
STOP = None             # the action "stop thinking and play"
FEATURE_NAMES = ["bias", "unrest", "check", "capture", "line-length", "is-best-move", "behind-best",
                 "time-used", "best-line-length"]


# One position in the search tree. The score is always for white, also when we play with black.
class Node:

    def __init__(self, move, parent, score, check, capture, terminal):
        self.move = move                # the move that leads to this position
        self.parent = parent
        self.children = []
        self.score = score
        self.check = check
        self.capture = capture
        self.terminal = terminal        # the game is over here
        self.length = 0                 # how many plies from the start of the tree
        self.unrest = 0                 # how many pawns did the score change by this move?
        if parent:
            self.length = parent.length + 1
            pawns_changed = abs(score - parent.score) / 100
            self.unrest = min(pawns_changed, 3)     # more than 3 pawns counts as 3


# Normal minimax. It does not stop at a fixed depth, but where our tree ends.
def minimax(node: Node, white_to_move: bool) -> float:
    if not node.children:
        return node.score
    scores = [minimax(child, not white_to_move) for child in node.children]
    if white_to_move:
        node.score = max(scores)
    else:
        node.score = min(scores)
    return node.score


# If the game is over we know the score, so we do not need the network. Otherwise this returns None.
def get_end_score(board: Board):
    if board.is_checkmate():
        if board.turn == chess.WHITE:
            return -MATE_SCORE          # white is to move and lost
        return MATE_SCORE
    if board.is_stalemate() or board.is_insufficient_material() or board.is_fifty_moves() or board.is_repetition(3):
        return 0
    return None


# The world of the RL agent, like gridworld and Pac-Man in lab 3. This object is also the state:
# the tree we have so far, and how much of our time is used.
class SearchTree:

    def __init__(self, board: Board, utility: NNUtility):
        self.board = board.copy()
        self.white = board.turn == chess.WHITE
        self.sign = 1 if self.white else -1
        self.utility = utility
        self.nodes = 0
        self.time_used = 0      # between 0 and 1, the agent fills this in

        # Start with a tree of 1 ply: all our moves, each with a score from the network
        self.root = Node(None, None, utility.board_value(board), False, False, False)
        self.add_replies(self.root)
        self.moves = self.root.children

        # These 3 lists have 1 place per move
        self.leaves = [None] * len(self.moves)                  # where does its best line end?
        self.scores = np.zeros(len(self.moves))                 # the score there, high = good for us
        self.is_legal = np.zeros(len(self.moves), dtype=bool)   # can we search it deeper?
        for action in range(len(self.moves)):
            self.follow_best_line(action)

    # The moves that we can still search deeper. STOP is always allowed too
    def get_legal_actions(self):
        return [action for action in range(len(self.moves)) if self.is_legal[action]]

    def is_terminal(self):
        if self.time_used >= 1:
            return True
        # We found a mate, it can't get any better
        if self.scores.max() >= MATE_SCORE - MAX_LENGTH:
            return True
        # Nothing left to search
        return not self.is_legal.any()

    # Search move number `action` one ply deeper
    def do_action(self, action):
        self.add_replies(self.leaves[action])
        minimax(self.moves[action], not self.white)     # we just moved, so now it is the opponent's turn
        self.follow_best_line(action)                   # the best line can be a different one now

    # Walk from a move to the end of its best line, and remember what we find there
    def follow_best_line(self, action):
        leaf = self.moves[action]
        while leaf.children:
            leaf = self.best_child(leaf)
        self.leaves[action] = leaf
        self.scores[action] = self.sign * leaf.score
        self.is_legal[action] = not leaf.terminal and leaf.length < MAX_LENGTH

    # White picks the reply with the highest score, black the one with the lowest
    def best_child(self, node):
        we_are_to_move = node.length % 2 == 0
        if we_are_to_move:
            white_to_move = self.white
        else:
            white_to_move = not self.white

        if white_to_move:
            return max(node.children, key=lambda child: child.score)
        return min(node.children, key=lambda child: child.score)

    # The number of the move with the best score
    def best_move(self):
        return int(np.argmax(self.scores))

    # A table with 1 row per move and 1 column per feature. In lab 3 we got 1 row at a time,
    # but here we need all of them for every step. Everything is between 0 and 1.
    # The last 2 columns are the same for all moves: without them the agent can't learn when to stop.
    def get_features(self):
        best = self.best_move()
        best_score = self.scores[best]
        best_length = self.leaves[best].length

        table = []
        for action, leaf in enumerate(self.leaves):
            pawns_behind = (best_score - self.scores[action]) / 100
            table.append([
                1,                              # bias
                leaf.unrest / 3,                # unrest
                leaf.check,                     # check
                leaf.capture,                   # capture
                leaf.length / MAX_LENGTH,       # line-length
                action == best,                 # is-best-move
                min(pawns_behind, 3) / 3,       # behind-best
                min(self.time_used, 1),         # time-used
                best_length / MAX_LENGTH,       # best-line-length
            ])
        return np.array(table, dtype=float)

    # All moves from the current position to this node
    def get_line(self, node):
        moves = []
        while node.parent:
            moves.append(node.move)
            node = node.parent
        moves.reverse()
        return moves

    # Put all possible replies under a node
    def add_replies(self, node):
        # Play the moves on the board, look at the replies, and take the moves back
        line = self.get_line(node)
        for move in line:
            self.board.push(move)
        replies = self.evaluate_replies()
        for move in line:
            self.board.pop()

        for reply in replies:
            child = Node(reply["move"], node, reply["score"], reply["check"], reply["capture"], reply["terminal"])
            # A mate in 1 has to be better than a mate in 3
            if child.score == MATE_SCORE:
                child.score -= child.length
            elif child.score == -MATE_SCORE:
                child.score += child.length
            node.children.append(child)
        self.nodes += len(replies)

    # Try every move on the board and give it a score
    def evaluate_replies(self):
        replies = []
        for move in list(self.board.legal_moves):
            reply = {"move": move, "capture": self.board.is_capture(move)}
            self.board.push(move)
            reply["check"] = self.board.is_check()
            reply["score"] = get_end_score(self.board)
            reply["terminal"] = reply["score"] is not None
            reply["fen"] = self.board.fen()
            self.board.pop()
            replies.append(reply)

        # The game goes on after these moves, so the network has to give the score.
        # They go through the network together, that is much faster than one by one.
        unknown = [reply for reply in replies if not reply["terminal"]]
        if unknown:
            inputs = [fen_to_input(reply["fen"]) for reply in unknown]
            scores = self.utility.evaluate_batch(inputs)
            for reply, score in zip(unknown, scores):
                reply["score"] = score
        return replies


# This is the ApproximateQAgent of lab 3
class ApproximateQLearner:

    def __init__(self, weights=None):
        if weights is None:
            weights = np.zeros(len(FEATURE_NAMES))      # start of the training
        self.weights = weights

    # Q = weights * features, for all moves at once
    def get_q_values(self, state):
        q_values = state.get_features() @ self.weights
        for action in range(len(q_values)):
            if not state.is_legal[action]:
                q_values[action] = -np.inf      # this one can't go deeper, so never choose it
        return q_values

    # Stopping is always worth 0, so we only continue if there is something better than that
    def compute_action_from_q_values(self, state):
        q_values = self.get_q_values(state)
        action = int(np.argmax(q_values))
        if q_values[action] > 0:
            return action
        return STOP

    def compute_value_from_q_values(self, state):
        if state.is_terminal():
            return 0
        return max(0, self.get_q_values(state).max())

    # Same formula as in lab 3. We give the features instead of the old state, because the tree
    # has already grown at this point and the old state is gone.
    def update(self, features, next_state, reward, alpha):
        q_value = features @ self.weights
        difference = reward + DISCOUNT * self.compute_value_from_q_values(next_state) - q_value
        self.weights += alpha * difference * features


class RLAgent(Agent):

    name = "Red Bull RL"

    author = "Liam Joris & Senne Leplang"

    def __init__(self, utility: NNUtility, time_limit_move: float):
        super().__init__(utility, time_limit_move)
        with open(WEIGHTS_FILE, encoding="utf-8") as file:
            weights = json.load(file)
        self.learner = ApproximateQLearner(np.array([weights[name] for name in FEATURE_NAMES]))

    # While playing we only use the weights: no exploration and no learning
    def get_action(self, state):
        return self.learner.compute_action_from_q_values(state)

    def calculate_move(self, board: Board, constraints: dict[str, int] = {}) -> Move:
        start = time.time()
        state = SearchTree(board, self.utility)

        # With only 1 legal move there is nothing to think about
        while len(state.moves) > 1:
            state.time_used = (time.time() - start) / self.time_limit_move
            if state.is_terminal():
                break
            action = self.get_action(state)
            if action is STOP:
                break
            state.do_action(action)

        best = state.best_move()
        self.print_info(state, best, time.time() - start)
        return state.moves[best].move

    # The line that En Croissant shows while we play
    def print_info(self, state, best, seconds):
        leaf = state.leaves[best]
        score = int(state.scores[best])
        milliseconds = int(seconds * 1000)
        line = " ".join(move.uci() for move in state.get_line(leaf))
        print(f"info depth {leaf.length} nodes {state.nodes} score cp {score} time {milliseconds} pv {line}", flush=True)
