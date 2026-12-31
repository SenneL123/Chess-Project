import chess
from chess import Board, Move
from fiveaichess.agents.agent import Agent
import time
from fiveaichess.agents.search_tree import Node, extend_line

TIME_LIMIT = 3
DEPTH = 2
MATE_SCORE = 100_000

class RedBull(Agent):

    name = "RedBull"
    author = "Liam and Senne"

    def calculate_move_simple_DFS(self, board: Board, constraints: dict[str, int] = {}):
        if board.turn == chess.WHITE:
            sign = 1
        else:
            sign = -1

        best_move = None
        best_score = float('-inf')
        list_moves = list(board.legal_moves)  # list of the moves

        for move in list_moves:
            board.push(move)
            evaluated_move = self.minimax(board, DEPTH - 1)
            if evaluated_move*sign > best_score:
                best_score = evaluated_move*sign
                best_move = move
            board.pop()

        return best_move

    def calculate_move(self, board, constraints: dict[str, int] = {}):
        start_time = time.time()
        root = Node(None,None)
        root.expand(board,self.utility)
        root.update_scores(board.turn)

        for child in root.children:
            extend_line([child],board, self.utility)

        while time.time() - start_time < TIME_LIMIT:
            interesting_lines = []
            quiet_lines = []
            for child in root.children:
                line = child.get_best_line()
                if line[-1].interesting:
                    interesting_lines.append(line)
                elif not line[-1].finished:
                    quiet_lines.append(line)

            if interesting_lines:
                line = min(interesting_lines, key=len)
            elif quiet_lines:
                line = min(quiet_lines, key=len)
            else:
                break

            extend_line(line, board, self.utility)

        for child in root.children:
            if child.score == root.score:
                return child.move


    def minimax(self, board: Board, depth: int):
        if board.is_checkmate():
            if board.turn == chess.WHITE:
                return -(MATE_SCORE + depth)
            return (MATE_SCORE + depth)

        if board.is_game_over():
            return 0

        if depth == 0:
            return self.utility.board_value(board)

        if board.turn == chess.WHITE:
            best_score = float('-inf')
            for move in list(board.legal_moves):
                board.push(move)
                evaluated_move = self.minimax(board, depth - 1)
                if evaluated_move > best_score:
                    best_score = evaluated_move
                board.pop()
            return best_score

        else:
            best_score = float('inf')
            for move in list(board.legal_moves):
                board.push(move)
                evaluated_move = self.minimax(board, depth - 1)
                if evaluated_move < best_score:
                    best_score = evaluated_move
                board.pop()
            return best_score
