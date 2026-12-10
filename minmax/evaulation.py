from utils.board import *

# Evaluate how favorable the current board is for the AI
def evaluate_board(board, ai_piece):
    score = 0

    # Figure out what the opponent's piece is
    if ai_piece == RED:
        opponent_piece = YELLOW
    else:
        opponent_piece = RED

    # Give extra points for taking up the center column
    for row in range(ROWS):
        if board[row][COLS // 2] == ai_piece:
            score += 3
        elif board[row][COLS // 2] == opponent_piece:
            score -= 3

    # Store all possible groups of four spaces
    windows = []

    # Horizontal
    for row in range(ROWS):
        for col in range(COLS - 3):
            windows.append([board[row][col + offset] for offset in range(4)])

    # Vertical
    for row in range(ROWS - 3):
        for col in range(COLS):
            windows.append([board[row + offset][col] for offset in range(4)])

    # Diagonal bottom left to top right
    for row in range(3, ROWS):
        for col in range(COLS - 3):
            windows.append([board[row - offset][col + offset] for offset in range(4)])

    # Diagonal top left to bottom right
    for row in range(ROWS - 3):
        for col in range(COLS - 3):
            windows.append([board[row + offset][col + offset] for offset in range(4)])

    # Evaluate each group of four spaces
    for window in windows:
        ai_count = window.count(ai_piece)
        opponent_count = window.count(opponent_piece)
        empty_count = window.count(EMPTY)

        # Score opportunities for the AI
        if ai_count == 3 and empty_count == 1:
            score += 100
        elif ai_count == 2 and empty_count == 2:
            score += 10

        # Score opportunities for the opponent
        if opponent_count == 3 and empty_count == 1:
            score -= 100
        elif opponent_count == 2 and empty_count == 2:
            score -= 10

    return score