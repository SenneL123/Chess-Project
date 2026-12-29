# Red Bull Engine: 5AI Chess Project

Liam Joris & Senne Leplang

A chess engine that learns how to search:

1. **Neural network** (supervised learning, lab 2): how good is this position? Trained on 160 000 positions with scores from Stockfish.
2. **RL agent** (approximate Q-learning, lab 3): which line do we search deeper, and when do we stop? There is no fixed search depth.
3. **Minimax**: brings the scores in the search tree to the top.

## Installation

Python 3.10 or newer. In the project folder:

```bash
python -m venv .venv
.venv\Scripts\activate          # Linux: source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

## Running

`fiveaichess.bat` (Windows) or `bash fiveaichess.sh` (Linux) starts the engine. To test it, type `uci`, then
`position startpos` and `go`. It thinks for at most 3 s per move.

In En Croissant: add the `.bat` file with its full path in `engines.json`.

## Where is what?

```
fiveaichess/                    everything you need to PLAY
    engines/rl_engine.py        starts the engine
    engines/uci_engine.py       talks to En Croissant
    agents/rl_agent.py          the RL agent: search tree, minimax and Q-learning
    utilities/nn_utility.py     gives positions a score with the neural network
    utilities/nn_model.py       the neural network itself
    utilities/nn_input.py       turns a position into the input of the network

scripts/                        everything we used to LEARN
    nn/nn_1_data.py             1. collect positions from Lichess
    nn/nn_2_labels.py           2. ask Stockfish for the scores
    nn/nn_3_train.py            3. train the network
    nn/nn_4_test.py             4. test it
    nn/material.py              just counting the pieces, to compare with
    rl/rl_1_data.py             1. ask Stockfish for the score of every move
    rl/rl_2_train.py            2. learn the 9 weights and test them

data/
    nn/chessnet_small.pth       what the network learned
    nn/labeled_positions.csv    positions with scores
    rl/rl_weights.json          what the RL agent learned
    rl/rl_data.json             positions to learn from
    rl/rl_test.json             positions to test on
```

## Training again (not needed to play)

```bash
python scripts/nn/nn_1_data.py
python scripts/nn/nn_2_labels.py
python scripts/nn/nn_3_train.py
python scripts/nn/nn_4_test.py
python scripts/rl/rl_1_data.py
python scripts/rl/rl_2_train.py
```

`nn_3_train.py` also saves the loss of every epoch in `data/nn/train_progress.csv`.

`nn_2_labels.py` and `rl_1_data.py` need Stockfish in `fiveaichess/engines/`
(`stockfish-windows-x86-64-universal.exe`, see https://stockfishchess.org).
