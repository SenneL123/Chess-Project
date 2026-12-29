# Step 1 for the neural network: collect positions from real games on Lichess.
import io
import random
import time
from pathlib import Path

import chess.pgn
import pandas as pd
import requests
import zstandard

## PARAMETERS

YEAR, MONTH = 2019, 3            # always the same month, so we always get the same data
NUM_POSITIONS = 1_000_000        # the current network was trained with 200_000, this is for the next training
POSITIONS_PER_GAME = 10          # only a few per game, because positions from the same game look alike
MIN_PLIES = 20                   # skip very short games
RANDOM_SEED = 42

URL = f"https://database.lichess.org/standard/lichess_db_standard_rated_{YEAR}-{MONTH:02d}.pgn.zst"
OUTPUT_FILE = Path(__file__).resolve().parents[2] / "data" / "nn" / "positions.csv"


# Gives the games one by one while downloading, so we don't need to store the whole (huge) file
def read_games():
    with requests.get(URL, stream=True, timeout=60) as response:
        response.raise_for_status()
        unzipped = zstandard.ZstdDecompressor().stream_reader(response.raw, read_across_frames=True)
        text = io.TextIOWrapper(unzipped, encoding="utf-8")
        game = chess.pgn.read_game(text)
        while game is not None:
            if not game.errors:
                yield game
            game = chess.pgn.read_game(text)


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


# Pick 10 random moments from one game
def get_positions(game, game_number, rng):
    moves = list(game.mainline_moves())
    if len(moves) < MIN_PLIES:
        return []

    chosen = rng.sample(range(1, len(moves) + 1), POSITIONS_PER_GAME)
    # All 10 positions go to the same set. Otherwise the test set would look too much like the training set
    set_name = choose_set(rng)

    # Replay the game, and save the board at the chosen moments
    positions = []
    board = game.board()
    for ply, move in enumerate(moves, start=1):
        board.push(move)
        if ply in chosen and not board.is_game_over():
            fen = board.fen()
            positions.append({
                "game": game_number,
                "ply": ply,
                "fen": fen,
                "pieces": count_pieces(fen),
                "white_elo": game.headers.get("WhiteElo", ""),
                "black_elo": game.headers.get("BlackElo", ""),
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
    positions = []
    seen = set()
    start = time.time()

    for game_number, game in enumerate(read_games(), start=1):
        found = get_positions(game, game_number, rng)
        positions += remove_duplicates(found, seen)

        if game_number % 1000 == 0:
            seconds = time.time() - start
            print(f"{game_number:,} games read, {len(positions):,} positions, {seconds:.0f} s", flush=True)
        if len(positions) >= NUM_POSITIONS:
            break
    return pd.DataFrame(positions)


def main():
    print("Reading from:", URL)
    df = collect_positions()
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_FILE, index=False)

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
