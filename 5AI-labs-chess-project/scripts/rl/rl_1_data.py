# Step 1 for the RL agent: collect positions to practise on.
# For every position Stockfish tells us how good every move is. We need that later for the reward.
import csv
import json
import random
import time
from multiprocessing import Pool
from pathlib import Path

import chess
import chess.engine

## PARAMETERS

MINUTES = 5
WORKERS = 14
NODES = 10_000                  # how long Stockfish looks at 1 move
RANDOM_SEED = 7

ROOT = Path(__file__).resolve().parents[2]
STOCKFISH = ROOT / "fiveaichess" / "engines" / "stockfish-windows-x86-64-universal.exe"
POSITIONS_FILE = ROOT / "data" / "nn" / "labeled_positions.csv"
TEST_FILE = ROOT / "data" / "rl" / "rl_test.json"
OUTPUT_FILE = ROOT / "data" / "rl" / "rl_data.json"


# Score of every move, for the player who makes the move
def score_moves(engine, board):
    scores = {}
    for move in list(board.legal_moves):
        board.push(move)
        info = engine.analyse(board, chess.engine.Limit(nodes=NODES), game=object())
        # Now it is the opponent's turn, so his score with a minus is our score
        opponent_score = info["score"].relative.score(mate_score=10_000)
        scores[move.uci()] = -opponent_score
        board.pop()
    return scores


# Every worker starts its own Stockfish and continues until the time is up
def label_positions(fens):
    engine = chess.engine.SimpleEngine.popen_uci(str(STOCKFISH))
    engine.configure({"Threads": 1, "Hash": 16})
    positions = []
    end = time.time() + 60 * MINUTES
    for fen in fens:
        if time.time() > end:
            break
        board = chess.Board(fen)
        # With only a few moves there is not much to choose
        if board.legal_moves.count() >= 5:
            positions.append({"fen": fen, "stockfish": score_moves(engine, board)})
    engine.quit()
    return positions


# All positions from the validation set, per game. The network did not train on those.
# If one side is already winning by a lot, there is not much to learn, so we skip those positions.
def read_games():
    games = {}
    with open(POSITIONS_FILE, encoding="utf-8") as file:
        for row in csv.DictReader(file):
            if row["set"] == "valid" and abs(int(row["cp"])) < 500:
                game = row["game"]
                if game not in games:
                    games[game] = []
                games[game].append(row["fen"])
    return games.values()


# 1 position per game, and never from a game that is in our test set
def choose_positions():
    test_set = json.loads(TEST_FILE.read_text(encoding="utf-8"))
    test_fens = {position["fen"] for position in test_set}
    random.seed(RANDOM_SEED)
    chosen = []
    for fens in read_games():
        in_test_set = any(fen in test_fens for fen in fens)
        if not in_test_set:
            chosen.append(random.choice(fens))
    random.shuffle(chosen)
    return chosen


def main():
    fens = choose_positions()

    # Split the work: worker 0 gets positions 0, 14, 28, ... worker 1 gets 1, 15, 29, ...
    work = [fens[worker::WORKERS] for worker in range(WORKERS)]
    data = []
    with Pool(WORKERS) as pool:
        for positions in pool.map(label_positions, work):
            data += positions

    OUTPUT_FILE.write_text(json.dumps(data), encoding="utf-8")
    print(f"{len(data)} positions saved in {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
