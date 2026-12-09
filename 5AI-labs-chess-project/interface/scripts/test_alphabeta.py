"""
Testscript voor de AlphaBetaAgent.

Run vanuit de projectmap (met je venv actief):
    python scripts/test_alphabeta.py

Test 1: tactiek  -> vindt de agent mat-in-1 en een gratis dame?
Test 2: minimax vs alfa-bèta -> zelfde score? hoeveel nodes minder?
"""
import contextlib
import io
import os
import sys
import time

import chess

# zodat het script ook werkt zonder 'pip install -e .'
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fiveaichess.agents.alphabeta_agent import AlphaBetaAgent
from fiveaichess.utilities.material_utility import MaterialUtility


TACTICS = [
    # (omschrijving, FEN, verwachte zet in UCI)
    ("Wit: mat-in-1 op de onderste rij", "6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1", "a1a8"),
    ("Zwart: mat-in-1 op de onderste rij", "r5k1/8/8/8/8/8/5PPP/6K1 b - - 0 1", "a8a1"),
    ("Wit: gratis dame slaan", "4k3/8/8/3q4/8/8/8/3RK3 w - - 0 1", "d1d5"),
]

COMPARE = [
    ("Startpositie", chess.STARTING_FEN),
    ("Middenspel (Italiaans)", "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 3 3"),
]


def run(agent, fen):
    board = chess.Board(fen)
    t0 = time.time()
    with contextlib.redirect_stdout(io.StringIO()):  # 'info'-regel van de agent verbergen
        move = agent.calculate_move(board)
    return move, agent.last_score, agent.nodes, time.time() - t0


def test_tactics(depth=3, use_pruning=True):
    label = "alfa-bèta" if use_pruning else "minimax"
    print(f"\n=== Test 1: tactiek ({label}, diepte {depth}) ===")
    agent = AlphaBetaAgent(MaterialUtility(), 5.0, depth=depth, use_pruning=use_pruning)
    for desc, fen, expected in TACTICS:
        move, score, nodes, t = run(agent, fen)
        ok = "OK  " if move.uci() == expected else "FOUT"
        print(f"[{ok}] {desc:38s} zet {move.uci()} (verwacht {expected})  score {score}  nodes {nodes}")


def test_compare(max_depth=3):
    print(f"\n=== Test 2: minimax vs alfa-bèta ===")
    print(f"{'positie':24s} {'d':>2s} | {'score MM':>9s} {'nodes MM':>9s} {'t MM':>6s} | "
          f"{'score AB':>9s} {'nodes AB':>9s} {'t AB':>6s} | {'zelfde?':7s} {'% nodes':>7s}")
    for desc, fen in COMPARE:
        for d in range(1, max_depth + 1):
            mm = AlphaBetaAgent(MaterialUtility(), 5.0, depth=d, use_pruning=False)
            ab = AlphaBetaAgent(MaterialUtility(), 5.0, depth=d, use_pruning=True)
            _, s_mm, n_mm, t_mm = run(mm, fen)
            _, s_ab, n_ab, t_ab = run(ab, fen)
            same = "ja" if s_mm == s_ab else "NEE!"
            print(f"{desc:24s} {d:2d} | {s_mm:9} {n_mm:9d} {t_mm:6.2f} | "
                  f"{s_ab:9} {n_ab:9d} {t_ab:6.2f} | {same:7s} {100 * n_ab / max(n_mm, 1):6.1f}%")


if __name__ == "__main__":
    try:
        test_tactics(use_pruning=False)   # stap 1: minimax
        test_tactics(use_pruning=True)    # stap 2: alfa-bèta
        test_compare()
    except NotImplementedError as e:
        print(f"\nNog niet klaar: {e}")
