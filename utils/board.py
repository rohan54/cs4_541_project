ROWS = 6
COLS = 7
EMPTY = 0
RED = 1
YELLOW = 2
RED_R = "\033[31mR\033[0m"
YELLOW_Y = "\033[33mY\033[0m"

def create_board() -> list[list[int]]:
    board = []

    for row in range(ROWS):
        board.append([EMPTY] * COLS)

    return board

def print_board(board: list[list[int]]):

    print()

    for row in board:
        print("|", end="")

        for cell in row:
            if cell == EMPTY:
                print(" . ", end="")
            elif cell == RED:
                print(f" {RED_R} ", end="")
            else:
                print(f" {YELLOW_Y} ", end="")
        print("|")

    print("------------------------")
    print("  0  1  2  3  4  5  6")
    print()

def get_valid_moves(board: list[list[int]]) -> list[int]:
    valid_moves = []

    for col in range(COLS):
        if board[0][col] == EMPTY:
            valid_moves.append(col)

    return valid_moves

def drop_piece(board: list[list[int]], col: int, piece: int) -> bool:
    for row in range(ROWS - 1, -1, -1):

        if board[row][col] == EMPTY:
            board[row][col] = piece
            return True
    return False

def check_winner(board: list[list[int]], piece: int) -> bool:
    # Horizontal
    for row in range(ROWS):
        for col in range(COLS - 3):
            if all(board[row][col + i] == piece for i in range(4)):
                return True
    # Vertical
        for row in range(ROWS - 3):
            for col in range(COLS):
                if all(board[row + i][col] == piece for i in range(4)):
                    return True
    # Diagonal: bottom-left to top-right
    for row in range(3, ROWS):
        for col in range(COLS - 3):
            if all(board[row - i][col + i] == piece for i in range(4)):
                return True

    # Diagonal: top-left to bottom-right
    for row in range(ROWS - 3):
        for col in range(COLS - 3):
            if all(board[row + i][col + i] == piece for i in range(4)):
                return True

    return False

def is_board_full(board: list[list[int]]) -> bool:
    return len(get_valid_moves(board)) == 0

def grid2str(board: list[list[int]]) -> str:
    state = ''.join(str(cell) for row in board for cell in row)
    return state

def str2grid(state: str) -> list[list[int]]:
    board = []
    for i in range(0, len(state), COLS):
        row = [int(cell) for cell in state[i:i + COLS]]
        board.append(row)
    return board