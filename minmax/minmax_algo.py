from utils.board import *
from minmax.evaulation import evaluate_board

# Create a copy of the board to simulate moves without changing the original board
def copy_board(board):
    copied_board = []

    for row in board:
        copied_board.append(row.copy())

    return copied_board

# Recursively search possible moves using minimax with alpha beta pruning
def minimax(board, depth, alpha, beta, maximizing_player, ai_piece):

    # Figure out what the opponent's piece is
    if ai_piece == RED:
        opponent_piece = YELLOW
    else:
        opponent_piece = RED

    # Get all available moves
    valid_moves = get_valid_moves(board)

    # Check for a win, loss, or a tie
    if check_winner(board, ai_piece):
        return 1000000

    if check_winner(board, opponent_piece):
        return -1000000

    if is_board_full(board):
        return 0

    # Evaluate the board when the search depth is reached
    if depth <= 0:
        return evaluate_board(board, ai_piece)

    # Look for the best move for the maximizing player
    if maximizing_player:
        best_score = float("-inf")

        for col in valid_moves:
            copied_board = copy_board(board)
            drop_piece(copied_board, col, ai_piece)

            # Evaluate the opponent's response
            score = minimax(copied_board, depth - 1, alpha, beta, False, ai_piece)

            best_score = max(best_score, score)

            # Update alpha and prune unnecessary branches
            alpha = max(alpha, best_score)

            if alpha >= beta:
                break

        return best_score

    # Search for the best move for the minimizing player
    else:
        best_score = float("inf")

        for col in valid_moves:
            copied_board = copy_board(board)
            drop_piece(copied_board, col, opponent_piece)

            # Evaluate the AI's response
            score = minimax(copied_board, depth - 1, alpha, beta, True, ai_piece)

            best_score = min(best_score, score)

            # Update beta and prune unnecessary branches
            beta = min(beta, best_score)

            if alpha >= beta:
                break

        return best_score

# Find the best column for the AI to place its piece
def get_best_move(board, depth, ai_piece):
    valid_moves = get_valid_moves(board)
    best_score = float("-inf")
    best_move = None
    alpha = float("-inf")
    beta = float("inf")

    # Evaluate each available move
    for col in valid_moves:
        copied_board = copy_board(board)
        drop_piece(copied_board, col, ai_piece)

        score = minimax(copied_board, depth - 1, alpha, beta, False, ai_piece)

        # Update the best move if a better score is found
        if score > best_score:
            best_score = score
            best_move = col

        alpha = max(alpha, best_score)

    return best_move