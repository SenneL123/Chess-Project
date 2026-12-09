import math
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import chess
import chess.engine
import pandas as pd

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

# Instellingen
MAX_POSITIONS = 60_000   # ~1.600 unieke partijen (zet op None voor alles)
TIME_LIMIT = 0.02        # 20 ms per positie (~2800+ Elo, 5x sneller dan 0.1s)
NUM_WORKERS = max(1, (os.cpu_count() or 4) - 2)  # Laat 2 threads vrij voor Windows


def normalize_score(score):
    return math.tanh(score / 400)


def evaluate_chunk(fens):
    """Elke worker start zijn eigen Stockfish-engine en evalueert een lijst FENs."""
    engine = chess.engine.SimpleEngine.popen_uci(str(STOCKFISH_PATH))
    results = []
    try:
        for fen in fens:
            board = chess.Board(fen)
            info = engine.analyse(board, chess.engine.Limit(time=TIME_LIMIT))
            score = info["score"].pov(chess.WHITE)
            cp_score = score.score(mate_score=10000)
            results.append(normalize_score(cp_score))
    finally:
        engine.quit()
    return results


def evaluate_positions():
    if not STOCKFISH_PATH.exists():
        raise FileNotFoundError(f"Stockfish niet gevonden: {STOCKFISH_PATH}")
    if not CSV_PATH.exists():
        raise FileNotFoundError(f"CSV niet gevonden: {CSV_PATH}")

    df = pd.read_csv(CSV_PATH)
    if MAX_POSITIONS is not None:
        df = df.head(MAX_POSITIONS).copy()

    total = len(df)
    print(f"Aantal posities om te evalueren: {total:,}")
    print(f"Starting Stockfish op {NUM_WORKERS} parallelle workers (time={TIME_LIMIT}s)...")

    fens = df["fen"].tolist()
    chunk_size = 500
    chunks = [fens[i : i + chunk_size] for i in range(0, total, chunk_size)]

    targets = []
    evaluated = 0

    with ProcessPoolExecutor(max_workers=NUM_WORKERS) as executor:
        for chunk_results in executor.map(evaluate_chunk, chunks):
            targets.extend(chunk_results)
            evaluated += len(chunk_results)
            if evaluated % 2_000 == 0 or evaluated == total:
                print(f"Evaluated {evaluated:,}/{total:,} positions ({evaluated / total * 100:.1f}%)")

    df["target"] = targets
    df.to_csv(OUTPUT_PATH, index=False)

    print("-------------------------")
    print("EVALUATION COMPLETE")
    print(f"Opgeslagen rijen: {len(df):,}")
    print("Saved to:", OUTPUT_PATH)


if __name__ == "__main__":
    evaluate_positions()