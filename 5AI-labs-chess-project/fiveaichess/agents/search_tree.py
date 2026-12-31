import chess

MATE_SCORE = 100_000

def get_score(board, utility):
    if board.is_checkmate():
        if board.turn == chess.WHITE:
            return -(MATE_SCORE - board.ply())
        return (MATE_SCORE - board.ply())
    elif board.is_game_over():
        return 0
    else:
        return utility.board_value(board)

class Node:
    def __init__(self,move, parent=None):
        self.move = move
        self.parent = parent
        self.children = []
        self.score = None
        self.interesting = False
        self.finished = False

    def expand(self, board,utility):
        boards = []
        children_without_score = []

        for move in list(board.legal_moves):
            child = Node(move, self)
            if board.is_capture(move) or board.gives_check(move) or move.promotion is not None:
                child.interesting = True
            board.push(move)
            if board.is_game_over():
                child.interesting = False
                child.finished = True
                child.score = get_score(board, utility)
            else:
                boards.append(board.copy(stack=False))
                children_without_score.append(child)
            board.pop()
            self.children.append(child)

        if boards:
            scores = utility.board_values(boards)
            for child,score in zip(children_without_score,scores):
                child.score = score

    def update_scores(self, white_to_move):
        node = self
        while node is not None:
            scores=[]
            for child in node.children:
                scores.append(child.score)
            if node.children:
                if white_to_move == True:
                    node.score = max(scores)
                else:
                    node.score = min(scores)
            white_to_move = not white_to_move
            node = node.parent

    def get_best_line(self):
        node = self
        line = [self]
        while node.children:
            for child in node.children:
                if child.score == node.score:
                    node = child
                    break
            line.append(node)
        return line

def extend_line(line, board, utility):
    for node in line:
        board.push(node.move)
    line[-1].expand(board,utility)
    line[-1].update_scores(board.turn)
    for node in line:
        board.pop()
