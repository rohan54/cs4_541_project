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


def rl_self_play(Q_table, num_games=TOTAL_GAMES, epsilon=RL_EPSILON, lookahead=RL_LOOKAHEAD):
    """RL plays both sides, so you can see whether going first matters."""
    env = Connect4Board()
    red_wins = yellow_wins = draws = 0

    for _ in range(num_games):
        board_state = env.reset()
        piece = RED

        while True:
            col = select_action(Q_table, board_state, piece, epsilon, lookahead=lookahead)
            board_state, reward, done = env.step(col, piece)
            if done:
                if reward == WIN_REWARD:
                    if piece == RED:
                        red_wins += 1
                    else:
                        yellow_wins += 1
                else:
                    draws += 1
                break
            piece = other(piece)

    print("\n===== RL Self-Play =====")
    print(f"Games: {num_games}")
    print(f"Red wins: {red_wins}")
    print(f"Yellow wins: {yellow_wins}")
    print(f"Draws: {draws}")


def _play_vs_random(choose_fn, num_games, label):
    """Shared loop: an agent (choose_fn(board_state, piece) -> col) vs a random player.
    The agent plays RED in even games and YELLOW in odd games. RED moves first."""
    env = Connect4Board()
    results = {"win": 0, "loss": 0, "draw": 0}
    as_red = [0, 0, 0]     # W/L/D when the agent plays RED
    as_yellow = [0, 0, 0]  # W/L/D when the agent plays YELLOW
    agent_time = 0.0
    agent_moves = 0

    for game in range(num_games):
        agent_piece = RED if game % 2 == 0 else YELLOW
        bucket = as_red if agent_piece == RED else as_yellow
        board_state = env.reset()
        piece = RED

        while True:
            if piece == agent_piece:
                start = time.perf_counter()
                col = choose_fn(board_state, piece)
                agent_time += time.perf_counter() - start
                agent_moves += 1
            else:
                col = random.choice(get_valid_moves(str2grid(board_state)))

            board_state, reward, done = env.step(col, piece)
            if done:
                if reward == WIN_REWARD:
                    idx = 0 if piece == agent_piece else 1
                else:
                    idx = 2
                results[("win", "loss", "draw")[idx]] += 1
                bucket[idx] += 1
                break
            piece = other(piece)

    print(f"\n===== {label} vs Random =====")
    print(f"Games played: {num_games}")
    print(f"Wins: {results['win']}")
    print(f"Losses: {results['loss']}")
    print(f"Draws: {results['draw']}")
    print(f"\nAs RED    (W/L/D): {as_red[0]}/{as_red[1]}/{as_red[2]}")
    print(f"As YELLOW (W/L/D): {as_yellow[0]}/{as_yellow[1]}/{as_yellow[2]}")
    if agent_moves:
        print(f"Average time per move: {agent_time / agent_moves:.6f} s")
    return results


def rl_vs_random(Q_table, num_games=TOTAL_GAMES, epsilon=0.0, lookahead=RL_LOOKAHEAD):
    def choose(board_state, piece):
        return select_action(Q_table, board_state, piece, epsilon, lookahead=lookahead)

    return _play_vs_random(choose, num_games, "RL")


def minimax_vs_random(num_games=TOTAL_GAMES, depth=SEARCH_DEPTH):
    def choose(board_state, piece):
        return get_best_move(str2grid(board_state), depth, piece)

    return _play_vs_random(choose, num_games, f"Minimax (depth {depth})")


if __name__ == "__main__":
    random.seed(42)

    Q_table = load_q_table(Q_TABLE_PATH)
    print("Number of states:", len(Q_table))

    compare_agents(Q_table, num_games=TOTAL_GAMES, depth=SEARCH_DEPTH)
    rl_self_play(Q_table, num_games=TOTAL_GAMES)