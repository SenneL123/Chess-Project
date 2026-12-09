
import chess
import chess.engine
import pandas as pd
import math
from pathlib import Path

# Paden
BASE_DIR = Path(__file__).resolve().parents[2]

STOCKFISH_PATH = (
    BASE_DIR
    / "fiveaichess"
    / "engines"
    / "stockfish-windows-x86-64-universal.exe"
)

DATA_DIR = BASE_DIR / "data"

CSV_PATH = DATA_DIR / "chess_positions.csv"

OUTPUT_PATH = DATA_DIR / "chess_positions_evaluated.csv"

# Stockfish instellingen
TIME_LIMIT = 0.1


def normalize_score(score):
    return math.tanh(score / 400)


def evaluate_positions():
    if not STOCKFISH_PATH.exists():
        raise FileNotFoundError(
            f"Stockfish niet gevonden: {STOCKFISH_PATH}"
        )

    if not CSV_PATH.exists():
        raise FileNotFoundError(
            f"CSV niet gevonden: {CSV_PATH}"
        )

    df = pd.read_csv(CSV_PATH)

    # Gebruik dit tijdelijk om eerst 100 posities te testen:
    df = df.head(100)

    print(f"Aantal posities: {len(df)}")
    print("Starting Stocfish")

    engine = chess.engine.SimpleEngine.popen_uci(
        str(STOCKFISH_PATH)
    )

    targets = []

    try:
        for position_number, (_, row) in enumerate(df.iterrows(), start=1):
            board = chess.Board(row["fen"])

            info = engine.analyse(
                board,
                chess.engine.Limit(time=TIME_LIMIT)
            )

            if "score" not in info:
                raise ValueError(
                    f"Stockfish gaf geen score terug voor positie {position_number}"
                )

            score = info["score"].pov(chess.WHITE)

            cp_score = score.score(mate_score=10000)

            target = normalize_score(cp_score)

            targets.append(target)

            if position_number % 100 == 0:
                print(f"Evaluated {position_number}/{len(df)} positions")

    finally:
        engine.quit()

    df["target"] = targets

    df.to_csv(OUTPUT_PATH, index=False)

    print("-------------------------")
    print("EVALUATION COMPLETE")
    print("-------------------------")
    print("Saved to:", OUTPUT_PATH)


if __name__ == "__main__":
    evaluate_positions()
