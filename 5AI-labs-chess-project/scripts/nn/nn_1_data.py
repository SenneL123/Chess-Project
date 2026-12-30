# Step 1 for the neural network: collect positions from real games on Lichess.
# You can stop with Ctrl + C: everything up to then is saved.
import io
import os
import random
import re
import time
from concurrent.futures import ProcessPoolExecutor
from itertools import islice
from pathlib import Path

import chess
import pandas as pd
import requests
import zstandard

## PARAMETERS

YEAR, MONTH = 2019, 3            # always the same month, so we always get the same data
NUM_POSITIONS = 10_000_000        # the current network was trained with 200_000, this is for the next training
POSITIONS_PER_GAME = 5          # only a few per game, because positions from the same game look alike
MIN_PLIES = 5                   # skip very short games
RANDOM_SEED = 42
WORKERS = min(60, max(1, (os.cpu_count() or 4) - 2))    # keep 2 cores free, Windows allows at most 61
BLOCK_SIZE = 20_000             # save after every 20 000 games

URL = f"https://database.lichess.org/standard/lichess_db_standard_rated_{YEAR}-{MONTH:02d}.pgn.zst"
OUTPUT_FILE = Path(__file__).resolve().parents[2] / "data" / "nn" / "positions.csv"


# Gives the games one by one while downloading, so we don't need to store the whole (huge) file.
# A game is some lines like [WhiteElo "1500"], and then 1 line with all the moves.
def read_games():
    with requests.get(URL, stream=True, timeout=60) as response:
        response.raise_for_status()
        unzipped = zstandard.ZstdDecompressor().stream_reader(response.raw, read_across_frames=True)
        headers = {}
        for line in io.TextIOWrapper(unzipped, encoding="utf-8"):
            if line.startswith("["):
                name, value = line[1:].split(" ", 1)
                headers[name] = value.split('"')[1]
            elif line.strip():
                yield headers, line
                headers = {}


# "1. e4 { [%clk 0:03:00] } e5 1-0" becomes ["e4", "e5"]
def get_moves(line):
    line = re.sub(r"\{.*?\}", "", line)                          # comments, like the clock
    words = line.split()[:-1]                                    # the last word is the result
    return [word.rstrip("!?") for word in words if not word[0].isdigit()]    # no move numbers


# Knights, bishops, rooks and queens together. At the start of a game this is 14.
def count_pieces(fen):
    board = fen.split()[0]
    count = 0
    for letter in board:
        if letter in "NBRQnbrq":
            count += 1
    return count


# 80 % train, 10 % validation, 10 % test
def choose_set(rng):
    number = rng.random()
    if number < 0.8:
        return "train"
    if number < 0.9:
        return "valid"
    return "test"


# Pick a few random moments from one game
def choose_moments(game_number, headers, line, rng):
    moves = get_moves(line)
    if len(moves) < MIN_PLIES:
        return None

    chosen = rng.sample(range(1, len(moves) + 1), POSITIONS_PER_GAME)
    # All positions of a game go to the same set. Otherwise the test set would look too much like the training set
    set_name = choose_set(rng)
    return game_number, headers, moves, chosen, set_name


# Replay the game, and save the board at the chosen moments. This is the slow part, so the workers do this
def get_positions(task):
    game_number, headers, moves, chosen, set_name = task
    positions = []
    board = chess.Board()
    for ply, move in enumerate(moves[:max(chosen)], start=1):
        board.push_san(move)
        if ply in chosen and not board.is_game_over():
            fen = board.fen()
            positions.append({
                "game": game_number,
                "ply": ply,
                "fen": fen,
                "pieces": count_pieces(fen),
                "white_elo": headers.get("WhiteElo", ""),
                "black_elo": headers.get("BlackElo", ""),
                "set": set_name,
            })
    return positions


# Leave out the positions that we already have (mostly openings)
def remove_duplicates(positions, seen):
    new_positions = []
    for position in positions:
        # The last 2 parts of a FEN are only move counters, so we don't compare those
        parts = position["fen"].split()
        key = " ".join(parts[:4])
        if key not in seen:
            seen.add(key)
            new_positions.append(position)
    return new_positions


def collect_positions():
    rng = random.Random(RANDOM_SEED)
    seen = set()
    total = 0
    start = time.time()
    games = enumerate(read_games(), start=1)

    with ProcessPoolExecutor(max_workers=WORKERS) as workers:
        while total < NUM_POSITIONS:
            block = list(islice(games, BLOCK_SIZE))
            if not block:
                break                   # no games left in this month
            tasks = [choose_moments(number, headers, line, rng) for number, (headers, line) in block]
            tasks = [task for task in tasks if task is not None]

            # map gives the results back in the right order, even if a later game is finished first
            positions = []
            for found in workers.map(get_positions, tasks, chunksize=200):
                positions += remove_duplicates(found, seen)
                if total + len(positions) >= NUM_POSITIONS:
                    break

            # Add this block to the file. Only the first block writes the names of the columns
            pd.DataFrame(positions).to_csv(OUTPUT_FILE, mode="a" if total else "w", header=not total, index=False)
            total += len(positions)
            print(f"{block[-1][0]:,} games read, {total:,} positions, {time.time() - start:.0f} s", flush=True)


def main():
    print("Reading from:", URL)
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    collect_positions()

    df = pd.read_csv(OUTPUT_FILE)
    print(f"\n{len(df):,} positions from {df['game'].nunique():,} games")
    print("\nPer set:")
    print(df["set"].value_counts().to_string())

    # Quick check: do we have enough of every phase of the game?
    few = (df["pieces"] <= 6).mean() * 100
    many = (df["pieces"] >= 12).mean() * 100
    print(f"\n0-6 pieces: {few:.1f} %, 7-11 pieces: {100 - few - many:.1f} %, 12+ pieces: {many:.1f} %")
    print("\nSaved in:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
