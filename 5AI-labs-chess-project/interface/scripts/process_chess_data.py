
import requests
import chess
import chess.pgn
import pandas as pd
import io
import random
import zstandard as zstd
from pathlib import Path

YEAR = random.randint(2015, 2025)
MONTH = random.randint(1, 12)

MAX_GAMES = 100000
MAX_GAMES_TO_SCAN = 1_000_000
RANDOM_SEED = 42

# Pad naar de data-map
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

OUTPUT_PATH = DATA_DIR / "chess_positions.csv"

url = (
    f"https://database.lichess.org/standard/"
    f"lichess_db_standard_rated_{YEAR}-{MONTH:02d}.pgn.zst"
)


# Reservoir Sampling algorithm

def fetch_random_games():
    print("Connecting to Lichess database")
    print(f"Jaar: {YEAR}, maand: {MONTH}")

    response = requests.get(url, stream=True, timeout=60)
    response.raise_for_status()

    reservoir = []
    total_games = 0

    rng = random.Random(RANDOM_SEED)

    try:
        decompressor = zstd.ZstdDecompressor()

        with decompressor.stream_reader(response.raw) as reader:
            text_stream = io.TextIOWrapper(reader, encoding="utf-8")

            while total_games < MAX_GAMES_TO_SCAN:
                game = chess.pgn.read_game(text_stream)

                if game is None:
                    break

                if game.errors:
                    continue

                total_games += 1

                exporter = chess.pgn.StringExporter(
                    headers=True,
                    variations=False,
                    comments=False
                )

                pgn = game.accept(exporter)

                if len(reservoir) < MAX_GAMES:
                    reservoir.append(pgn)
                else:
                    index = rng.randrange(total_games)

                    if index < MAX_GAMES:
                        reservoir[index] = pgn

                if total_games % 100_000 == 0:
                    print(f"Processed {total_games:,} games")

    finally:
        response.close()

    print(f"Total games scanned: {total_games:,}")
    print(f"Random games selected: {len(reservoir):,}")

    return reservoir


def extract_positions(games):
    positions = []

    for game_number, pgn in enumerate(games, start=1):
        game = chess.pgn.read_game(io.StringIO(pgn))

        if game is None:
            continue

        board = game.board()
        moves = list(game.mainline_moves())

        total_plies = len(moves)

        selected_plies = set(
            range(1, min(20, total_plies) + 1)
        )

        selected_plies.update(
            range(max(1, total_plies - 19), total_plies + 1)
        )

        for ply, move in enumerate(moves, start=1):
            board.push(move)

            if ply not in selected_plies:
                continue

            positions.append({
                "game_number": game_number,
                "ply": ply,
                "fen": board.fen(),
                "turn": "white" if board.turn else "black",
                "result": game.headers.get("Result", "*"),
                "white_elo": game.headers.get("WhiteElo", ""),
                "black_elo": game.headers.get("BlackElo", "")
            })

    return positions


def main():
    games = fetch_random_games()

    print("Extracting positions...")

    positions = extract_positions(games)

    df = pd.DataFrame(positions)

    # Sla de CSV op
    df.to_csv(OUTPUT_PATH, index=False)

    print("-------------------------")
    print("DATA COLLECTION COMPLETE")
    print("-------------------------")
    print(f"Games: {len(games)}")
    print(f"Positions: {len(df)}")
    print("Saved to:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
