#!/bin/bash
# Starts our final version: the RL agent with our neural network
cd "$(dirname "$0")"
python -m fiveaichess.engines.rl_engine
