import random
import time

from utils.board import *
from minmax.minmax_algo import get_best_move
from RL.RL_runner import (
    Connect4Board,
    load_q_table,
    select_action,
    other,
    WIN_REWARD,
)

SEARCH_DEPTH = 4
TOTAL_GAMES = 100
Q_TABLE_PATH = "connect4_q_table.pkl"

# Both agents are deterministic, so with epsilon=0 every game with the same
# colors is identical. A little randomness gives a more meaningful sample.
RL_EPSILON = 0.05
# True = RL also avoids moves that hand the opponent an immediate win.
RL_LOOKAHEAD = True


def play_game(Q_table, rl_piece, depth=SEARCH_DEPTH, rl_epsilon=RL_EPSILON, lookahead=RL_LOOKAHEAD):
    """Play one RL vs Minimax game. RED always moves first.

    Returns (winner, rl_time, rl_moves, minimax_time, minimax_moves).
    winner is RED, YELLOW, or None for a draw.
    """
    env = Connect4Board()
    board_state = env.reset()
    piece = RED

    rl_time = minimax_time = 0.0
    rl_moves = minimax_moves = 0
    winner = None

    while True:
        if piece == rl_piece:
            start = time.perf_counter()
            # select_action handles perspective + mirror symmetry internally
            col = select_action(Q_table, board_state, piece, rl_epsilon, lookahead=lookahead)
            rl_time += time.perf_counter() - start
            rl_moves += 1
        else:
            start = time.perf_counter()
            col = get_best_move(str2grid(board_state), depth, piece)
            minimax_time += time.perf_counter() - start
            minimax_moves += 1

        board_state, reward, done = env.step(col, piece)

        if done:
            if reward == WIN_REWARD:
                winner = piece
            break

        piece = other(piece)

    return winner, rl_time, rl_moves, minimax_time, minimax_moves


def compare_agents(Q_table, num_games=TOTAL_GAMES, depth=SEARCH_DEPTH):
    rl_wins = minimax_wins = draws = 0
    rl_as_red = [0, 0, 0]     # RL wins, minimax wins, draws when RL plays RED
    rl_as_yellow = [0, 0, 0]  # same when RL plays YELLOW

    total_rl_time = total_minimax_time = 0.0
    total_rl_moves = total_minimax_moves = 0

    for game in range(num_games):
        rl_piece = RED if game % 2 == 0 else YELLOW
        bucket = rl_as_red if rl_piece == RED else rl_as_yellow

        winner, rl_t, rl_n, mm_t, mm_n = play_game(Q_table, rl_piece, depth)

        total_rl_time += rl_t
        total_minimax_time += mm_t
        total_rl_moves += rl_n
        total_minimax_moves += mm_n

        if winner is None:
            draws += 1
            bucket[2] += 1
            result = "Draw"
        elif winner == rl_piece:
            rl_wins += 1
            bucket[0] += 1
            result = "RL wins"
        else:
            minimax_wins += 1
            bucket[1] += 1
            result = "Minimax wins"

        print(f"Game {game + 1}: {result} (RL={'RED' if rl_piece == RED else 'YELLOW'})")

    print("\n===== RL vs Minimax =====")
    print(f"Minimax depth: {depth}")
    print(f"Games played: {num_games}")
    print(f"RL wins: {rl_wins}")
    print(f"Minimax wins: {minimax_wins}")
    print(f"Draws: {draws}")
    print(f"\nRL as RED    (W/L/D): {rl_as_red[0]}/{rl_as_red[1]}/{rl_as_red[2]}")
    print(f"RL as YELLOW (W/L/D): {rl_as_yellow[0]}/{rl_as_yellow[1]}/{rl_as_yellow[2]}")

    if total_rl_moves:
        print(f"\nAverage RL time per move: {total_rl_time / total_rl_moves:.6f} s")
    if total_minimax_moves:
        print(f"Average Minimax time per move: {total_minimax_time / total_minimax_moves:.6f} s")


if __name__ == "__main__":
    random.seed(42)

    Q_table = load_q_table(Q_TABLE_PATH)
    print("Number of states:", len(Q_table))

    compare_agents(Q_table, num_games=TOTAL_GAMES, depth=SEARCH_DEPTH)
