import RL.main
from utils.board import *

def main():
    board = create_board()

    print_board(board)

    # drop_piece(board, 3, YELLOW)
    # drop_piece(board, 3, RED)
    # drop_piece(board, 2, YELLOW)
    drop_piece(board, 3, RED)
    drop_piece(board, 3, RED)
    drop_piece(board, 3, RED)
    drop_piece(board, 3, RED)

    print_board(board)
    state = grid2str(board)
    print(state)

    print("Valid moves:", get_valid_moves(board))
    print("RED winner:", check_winner(board, RED))
    print("Board full:", is_board_full(board))

    RL.main.main()


if __name__ == "__main__":
    main()



