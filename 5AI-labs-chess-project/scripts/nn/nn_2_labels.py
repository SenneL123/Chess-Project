# Step 2 for the neural network: ask Stockfish for the score of every position.
# This takes a while. You can stop with Ctrl + C, the next time it continues where it stopped.
import csv
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import chess
import chess.engine
import pandas as pd

## PARAMETERS

NODES = 10_000                   # not a time limit, because then the scores depend on how fast the computer is
SCALE = 400                      # target = tanh(cp / 400), a number between -1 and 1
MATE_SCORE = 10_000              # a mate counts as 100 pawns
WORKERS = max(1, (os.cpu_count() or 4) - 2)    # keep 2 cores free
BLOCK_SIZE = 500                 # save after every 500 positions

ROOT = Path(__file__).resolve().parents[2]
INPUT_FILE = ROOT / "data" / "nn" / "positions.csv"
OUTPUT_FILE = ROOT / "data" / "nn" / "labeled_positions.csv"
STOCKFISH = ROOT / "fiveaichess" / "engines" / "stockfish-windows-x86-64-universal.exe"


# Every worker starts its own Stockfish and does 1 block of positions
def label_block(fens):
    scores = []
    with chess.engine.SimpleEngine.popen_uci(str(STOCKFISH)) as stockfish:
        stockfish.configure({"Threads": 1, "Hash": 16})
        for fen in fens:
            board = chess.Board(fen)
            # A new game object every time, so Stockfish forgets the previous position
            info = stockfish.analyse(board, chess.engine.Limit(nodes=NODES), game=object())
            cp = info["score"].white().score(mate_score=MATE_SCORE)
            scores.append(cp)
    return scores


# Label these positions and add them to the output file
def label_positions(df):
    blocks = []
    for first in range(0, len(df), BLOCK_SIZE):
        blocks.append(df.iloc[first:first + BLOCK_SIZE])
    fens_per_block = [block["fen"].tolist() for block in blocks]

    start = time.time()
    done = 0
    with open(OUTPUT_FILE, "a", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        with ProcessPoolExecutor(max_workers=WORKERS) as workers:
            # map gives the results back in the right order, even if a later block is finished first
            results = workers.map(label_block, fens_per_block)
            for block, scores in zip(blocks, results):
                save_block(writer, block, scores)
                file.flush()
                done += len(block)
                if done % 5000 == 0:
                    print_progress(done, len(df), time.time() - start)


def save_block(writer, block, scores):
    for row, cp in zip(block.itertuples(index=False), scores):
        target = round(math.tanh(cp / SCALE), 6)
        writer.writerow([*row, cp, target])


def print_progress(done, total, seconds):
    speed = done / seconds
    minutes_left = (total - done) / speed / 60
    print(f"{done:,}/{total:,} labeled, {speed:.0f} per second, about {minutes_left:.0f} min left", flush=True)


# Every score has to be next to the right position, so both files need the same positions in the same order
def check_same_positions(df, labeled):
    if labeled["fen"].tolist() != df["fen"].head(len(labeled)).tolist():
        raise SystemExit("labeled_positions.csv does not match positions.csv: "
                         "remove labeled_positions.csv and start again.")


def main():
    if not STOCKFISH.exists():
        raise SystemExit(f"Stockfish not found: {STOCKFISH}")

    df = pd.read_csv(INPUT_FILE)

    # The first time we start with a file that only has the names of the columns
    if not OUTPUT_FILE.exists():
        columns = [*df.columns, "cp", "target"]
        pd.DataFrame(columns=columns).to_csv(OUTPUT_FILE, index=False)

    # Skip what we already did
    labeled = pd.read_csv(OUTPUT_FILE)
    check_same_positions(df, labeled)
    print(f"{len(df):,} positions, {len(labeled):,} already labeled, {WORKERS} workers")
    label_positions(df.iloc[len(labeled):])

    labeled = pd.read_csv(OUTPUT_FILE)
    check_same_positions(df, labeled)
    print(f"\nDone: {len(labeled):,} positions")
    print(f"Mean target: {labeled['target'].mean():.3f} (positive = better for white)")
    print("Saved in:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
