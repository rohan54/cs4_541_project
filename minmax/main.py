from utils.board import *
from minmax.minmax_algo import *

def main():
    board = create_board()

    print_board(board)

    drop_piece(board, 3, YELLOW)
    drop_piece(board, 3, RED)
    drop_piece(board, 2, YELLOW)

    print_board(board)

    print("Valid moves:", get_valid_moves(board))
    print("RED winner:", check_winner(board, RED))
    print("Board full:", is_board_full(board))

    print("Minmax Algo run starting...")
    # Set up a sample position
    # drop_piece(board, 3, YELLOW)
    # drop_piece(board, 2, RED)
    # drop_piece(board, 3, YELLOW)
    # drop_piece(board, 4, RED)

    print("Initialize Board:")
    # board = create_board()
    print_board(board)

    player = RED
    while True:
        column = get_best_move(board, depth=4, ai_piece=player)

        if column is None:
            print("No valid moves.")
            return

        drop_piece(board, column, player)
        print(f"{player} chose column {column}:")

        print("After move Board:")
        print_board(board)
        if check_winner(board, player):
            print(f"{player} wins!")
            break
        if is_board_full(board):
            print("It's a draw!")
            break

        player = YELLOW if player == RED else RED

if __name__ == "__main__":
    main()