import numpy as np

PIECES = "PNBRQKpnbrqk"         # capital letter = white, small letter = black


# Turns a position into 13 small boards of 8 x 8 with only zeros and ones, a bit like the images in lab 2.
# There is one board per kind of piece (in the order of PIECES), and the last one tells who is to move.
def fen_to_input(fen):
    data = np.zeros((13, 8, 8), dtype=np.uint8)
    board, turn = fen.split()[:2]

    # In a FEN "3" means 3 empty squares. We write those out, so we get 1 character per square
    board = board.replace("/", "")
    for number in "12345678":
        board = board.replace(number, "." * int(number))

    for square, letter in enumerate(board):
        if letter != ".":
            piece = PIECES.index(letter)
            row = square // 8
            column = square % 8
            data[piece, row, column] = 1

    if turn == "w":
        data[12] = 1
    return data
