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

# Play an interactive game in the terminal against the minimax AI
def play_against_minimax(depth=4, human_piece=RED, start_piece=RED):
    board = create_board()
    ai_piece = YELLOW if human_piece == RED else RED
    piece = start_piece

    human_label = "RED (R)" if human_piece == RED else "YELLOW (Y)"
    ai_label = "RED (R)" if ai_piece == RED else "YELLOW (Y)"
    print(f"\nStarting Connect 4! You are {human_label}; Minimax (depth {depth}) is {ai_label}.")
    print_board(board)

    while True:
        valid_moves = get_valid_moves(board)

        if piece == human_piece:
            shown = [c + 1 for c in valid_moves]
            while True:
                raw = input(f"Your turn ({human_label}) — choose column {shown}: ").strip()
                if raw.lower() in {"q", "quit", "exit"}:
                    print("Game exited.")
                    return
                try:
                    col = int(raw) - 1
                except ValueError:
                    print(f"Please enter an integer column from {shown}.")
                    continue
                if col not in valid_moves:
                    print(f"Column {col + 1} is invalid or full. Choose from {shown}.")
                    continue
                break
        else:
            col = get_best_move(board, depth, ai_piece)
            print(f"Minimax ({ai_label}) drops in column {col + 1}.")

        drop_piece(board, col, piece)
        print_board(board)

        if check_winner(board, piece):
            print("You win!" if piece == human_piece else "Minimax wins!")
            return

        if is_board_full(board):
            print("Board is full — Draw!")
            return

        piece = YELLOW if piece == RED else RED