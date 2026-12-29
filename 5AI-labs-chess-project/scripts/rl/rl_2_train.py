# Step 2 for the RL agent: learn the 9 weights with approximate Q-learning, like Pac-Man in lab 3.
import json
import random
import time
from pathlib import Path

import chess
import numpy as np

from fiveaichess.agents.rl_agent import FEATURE_NAMES, STOP, WEIGHTS_FILE, ApproximateQLearner, SearchTree
from fiveaichess.utilities.nn_utility import NNUtility

## PARAMETERS

LIVING_REWARD = -0.5        # thinking for the full 3 seconds costs half a pawn
TIME_LIMIT = 3              # seconds per move, the same as when we play
VALID_SIZE = 150            # number of positions
TRAIN_SIZE = 250
NUM_TRAINING = 600          # number of episodes, takes about 15 minutes per seed
SEEDS = (1, 2)
ALPHA = 0.005               # alpha and epsilon both go down to 0 during the training
EPSILON = 0.3
MAX_LOSS = 3                # a blunder counts as 3 pawns at most

DATA = Path(__file__).resolve().parents[2] / "data" / "rl"


# We see the same positions many times while training. This tree remembers the scores of the network
# and how long they took, so the training is faster but the agent still "pays" the real time.
class TrainingTree(SearchTree):

    def __init__(self, board, utility, cache):
        self.cache = cache
        self.seconds = 0        # how long the thinking took so far
        super().__init__(board, utility)

    def evaluate_replies(self):
        fen = self.board.fen()
        if fen not in self.cache:
            start = time.perf_counter()
            replies = super().evaluate_replies()
            seconds = time.perf_counter() - start
            self.cache[fen] = (replies, seconds)
        replies, seconds = self.cache[fen]
        self.seconds += seconds
        return replies


# One episode = thinking about one position
class Episode:

    def __init__(self, position, utility):
        if "cache" not in position:
            position["cache"] = {}
        self.state = TrainingTree(chess.Board(position["fen"]), utility, position["cache"])
        self.update_time()

        # For every move: how many pawns is it worse than the best move of Stockfish?
        stockfish = position["stockfish"]       # a score for every move
        best_score = max(stockfish.values())
        self.losses = []
        for node in self.state.moves:
            pawns_worse = (best_score - stockfish[node.move.uci()]) / 100
            self.losses.append(min(pawns_worse, MAX_LOSS))

    def update_time(self):
        self.state.time_used = self.state.seconds / TIME_LIMIT

    # The loss if we would stop thinking and play now
    def pawn_loss(self):
        return self.losses[self.state.best_move()]

    # The reward is the number of pawns we win by finding a better move, minus a bit for the time
    def do_action(self, action):
        old_loss = self.pawn_loss()
        old_time = self.state.time_used
        self.state.do_action(action)
        self.update_time()
        pawns_won = old_loss - self.pawn_loss()
        extra_time = self.state.time_used - old_time
        return pawns_won + LIVING_REWARD * extra_time


# decay goes from 1 (start of the training) to 0 (end)
def choose_training_action(learner, state, decay, rng):
    q_values = learner.get_q_values(state)
    action = int(np.argmax(q_values))
    if rng.random() < EPSILON * decay:              # exploration, like flipCoin in lab 3
        return rng.choice(state.get_legal_actions())
    if q_values[action] > 0:
        return action
    # The agent wants to stop. In the beginning we mostly don't allow that yet,
    # otherwise it stops immediately and never finds out what thinking is good for.
    if rng.random() > decay:
        return STOP
    return action


def play_episode(episode, learner, decay, rng):
    state = episode.state
    while not state.is_terminal():
        action = choose_training_action(learner, state, decay, rng)
        if action is STOP:
            break
        features = state.get_features()[action]     # before the action, because it changes the state
        reward = episode.do_action(action)
        learner.update(features, state, reward, ALPHA * decay)


def train(positions, utility, seed):
    rng = random.Random(seed)
    learner = ApproximateQLearner()
    for number in range(NUM_TRAINING):
        decay = 1 - number / NUM_TRAINING
        episode = Episode(rng.choice(positions), utility)
        play_episode(episode, learner, decay, rng)
    return learner


# Think about 1 position without learning
def think(position, utility, get_action):
    episode = Episode(position, utility)
    while not episode.state.is_terminal():
        action = get_action(episode.state)
        if action is STOP:
            break
        episode.do_action(action)
    return episode.pawn_loss(), min(episode.state.seconds, TIME_LIMIT)


# Average loss in pawns and average time per move
def evaluate(positions, utility, get_action):
    losses = []
    times = []
    for position in positions:
        loss, seconds = think(position, utility, get_action)
        losses.append(loss)
        times.append(seconds)
    return np.mean(losses), np.mean(times)


def play_at_once(state):
    return STOP


def load_positions(name):
    return json.loads((DATA / name).read_text(encoding="utf-8"))


def save_weights(learner):
    print("\nWeights:")
    weights = {}
    for name, weight in zip(FEATURE_NAMES, learner.weights):
        weights[name] = round(float(weight), 4)
        print(f"  {name:18s}{weight:+.3f}")
    WEIGHTS_FILE.write_text(json.dumps(weights, indent=2), encoding="utf-8")


def main():
    utility = NNUtility()
    test_set = load_positions("rl_test.json")
    positions = load_positions("rl_data.json")
    random.Random(5).shuffle(positions)
    valid_set = positions[:VALID_SIZE]
    train_set = positions[VALID_SIZE:VALID_SIZE + TRAIN_SIZE]

    # The result depends a bit on the seed. We keep the best one on the validation set,
    # like we kept the best epoch in lab 2.
    best_loss = float("inf")
    for seed in SEEDS:
        learner = train(train_set, utility, seed)
        loss, seconds = evaluate(valid_set, utility, learner.compute_action_from_q_values)
        print(f"seed {seed}: loss of {loss:.2f} pawns on the validation set, {seconds:.2f} s per move", flush=True)
        if loss < best_loss:
            best_loss = loss
            best_learner = learner

    save_weights(best_learner)

    print(f"\nTest on {len(test_set)} positions:")
    loss, seconds = evaluate(test_set, utility, play_at_once)
    print(f"  play at once: loss of {loss:.2f} pawns, {seconds:.2f} s per move")
    loss, seconds = evaluate(test_set, utility, best_learner.compute_action_from_q_values)
    print(f"  RL agent:     loss of {loss:.2f} pawns, {seconds:.2f} s per move")


if __name__ == "__main__":
    main()
