import os
import pickle
import random

import numpy as np

from utils.board import *

MAX_MOVES_FOR_CONNECT_4 = 42
DEFAULT_Q_PATH = "connect4_q_table.pkl"

WIN_REWARD = 10.0
DRAW_REWARD = 0.0
STEP_REWARD = 0.0

class Connect4Board:
    """Connect 4 board representation and game logic."""

    def __init__(self):
        self.board = grid2str(create_board())

    def reset(self) -> str:
        self.board = grid2str(create_board())
        return self.board

    def print_board(self):
        print_board(str2grid(self.board))

    def is_full(self) -> bool:
        return is_board_full(str2grid(self.board))

    def get_valid_moves(self) -> list[int]:
        return get_valid_moves(str2grid(self.board))

    def drop_piece(self, col, piece) -> bool:
        grid = str2grid(self.board)
        success = drop_piece(grid, col, piece)
        self.board = grid2str(grid)
        return success

    def check_winner(self, piece) -> bool:
        return check_winner(str2grid(self.board), piece)

    def step(self, picked_col: int, piece: int) -> tuple[str, float, bool]:
        """Execute action and return (next_board, reward, done)."""
        if picked_col < 0 or picked_col >= COLS:
            raise ValueError(f"Invalid action: {picked_col}. Must be between 0 and {COLS - 1}.")
        if not self.drop_piece(picked_col, piece):
            raise ValueError(f"Column {picked_col} is full. Cannot drop piece.")

        if self.check_winner(piece):
            return self.board, WIN_REWARD, True
        if self.is_full():
            return self.board, DRAW_REWARD, True
        return self.board, STEP_REWARD, False



# State helpers
def other(piece: int) -> int:
    return YELLOW if piece == RED else RED


def get_invert_state(board: str) -> str:
    """Swap RED and YELLOW pieces."""
    grid = str2grid(board)
    inverted = [[YELLOW if c == RED else RED if c == YELLOW else EMPTY for c in row] for row in grid]
    return grid2str(inverted)


def mirror_board(board: str) -> str:
    """Left-right mirror of the board."""
    return grid2str([row[::-1] for row in str2grid(board)])


def to_key(board: str, piece: int) -> tuple[str, bool]:
    """
    Canonical Q-table key for `piece` about to move.
      1. Perspective: the player to move is always RED.
      2. Symmetry: a board and its mirror share one entry (the smaller string wins).
    Returns (key, mirrored). If mirrored, a real column c maps to key column COLS-1-c.
    """
    s = board if piece == RED else get_invert_state(board)
    m = mirror_board(s)
    return (s, False) if s <= m else (m, True)


def key_col(col: int, mirrored: bool) -> int:
    return COLS - 1 - col if mirrored else col


def valid_cols(board: str) -> list[int]:
    return get_valid_moves(str2grid(board))


# Tactics (win / block / don't hand over a win)
def wins_if(board: str, col: int, piece: int) -> bool:
    grid = str2grid(board)
    if not drop_piece(grid, col, piece):
        return False
    return check_winner(grid, piece)


def tactical_move(board: str, piece: int, valid: list[int]):
    """Winning move if one exists, else a move that blocks the opponent's win, else None."""
    for who in (piece, other(piece)):
        for col in valid:
            if wins_if(board, col, who):
                return col
    return None


def safe_moves(board: str, piece: int, valid: list[int]) -> list[int]:
    """Moves that do not let the opponent win immediately. Falls back to all moves."""
    opp = other(piece)
    safe = []
    for col in valid:
        grid = str2grid(board)
        drop_piece(grid, col, piece)
        nb = grid2str(grid)
        if not any(wins_if(nb, c, opp) for c in valid_cols(nb)):
            safe.append(col)
    return safe if safe else valid


# Action selection
def select_action(Q: dict, board: str, piece: int, epsilon: float, lookahead: bool = False) -> int:
    """
    1. Take an immediate win, otherwise block an immediate loss.
    2. Optionally filter out moves that hand the opponent a win (`lookahead`).
    3. Epsilon-greedy over Q-values with random tie-breaking.
    """
    valid = valid_cols(board)
    if not valid:
        raise ValueError("No valid moves available.")

    forced = tactical_move(board, piece, valid)
    if forced is not None:
        return forced

    candidates = safe_moves(board, piece, valid) if lookahead else valid

    if random.random() < epsilon:
        return random.choice(candidates)

    # Older Q-tables store per-column dictionaries and do not fold mirrors.
    legacy = bool(Q) and isinstance(next(iter(Q.values())), dict)
    if legacy:
        key = board if piece == RED else get_invert_state(board)
        mirrored = False
    else:
        key, mirrored = to_key(board, piece)
    q = Q.get(key)
    if q is None:
        return random.choice(candidates)

    values = {c: q[key_col(c, mirrored)] for c in candidates}
    best = max(values.values())
    return random.choice([c for c, v in values.items() if v == best])

# Plot grapgh
def plot_training_progress(history: list, filename: str = "training_progress.png") -> None:
    """history = [(episode, win_rate, loss_rate, draw_rate), ...]"""
    import matplotlib.pyplot as plt

    eps = [h[0] for h in history]
    plt.figure(figsize=(8, 4.5))
    plt.plot(eps, [h[1] for h in history], marker="o", label="Win", color="green")
    plt.plot(eps, [h[2] for h in history], marker="o", label="Loss", color="red")
    plt.plot(eps, [h[3] for h in history], marker="o", label="Draw", color="gray")
    plt.title("Connect 4 Q-Learning: Performance vs Random Player")
    plt.xlabel("Training episode")
    plt.ylabel("Rate")
    plt.ylim(0, 1.05)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    plt.show()

# Training/evaluation
def evaluate_vs_random(Q: dict, games: int = 200, lookahead: bool = False) -> dict:
    """Play the greedy model against a random player, alternating who moves first."""
    env = Connect4Board()
    results = {"win": 0, "loss": 0, "draw": 0}

    for g in range(games):
        model_piece = RED if g % 2 == 0 else YELLOW
        piece = RED
        board = env.reset()
        while True:
            if piece == model_piece:
                col = select_action(Q, board, piece, 0.0, lookahead=lookahead)
            else:
                col = random.choice(valid_cols(board))
            board, reward, done = env.step(col, piece)
            if done:
                if reward == WIN_REWARD:
                    results["win" if piece == model_piece else "loss"] += 1
                else:
                    results["draw"] += 1
                break
            piece = other(piece)

    return results

def train_q_learning_connect_4(
        episodes: int = 200000,
        eta: float = 0.2,
        gamma: float = 0.95,
        eps_start: float = 0.3,
        eps_min: float = 0.05,
        decay_fraction: float = 0.8,
        lookahead: bool = False,
        log_every: int = 10000,
        history: list | None = None,   # For plot
        eval_every: int = 0,           # For plot
        eval_games: int = 200,         # For plot
) -> dict:
    """
    Self-play Q-learning (negamax form). One shared Q-table, always from the
    perspective of the player to move, with mirror symmetry folded in.

        Q(s,a) <- Q(s,a) + eta * (r - gamma * max_a' Q(s',a') - Q(s,a))

    The minus sign is because s' belongs to the opponent.
    Epsilon decays linearly over the first `decay_fraction` of training.
    """
    env = Connect4Board()
    Q: dict[str, list[float]] = {}
    decay_episodes = max(1, int(episodes * decay_fraction))

    for ep in range(episodes):
        epsilon = max(eps_min, eps_start - (eps_start - eps_min) * ep / decay_episodes)
        board = env.reset()
        piece = RED if ep % 2 == 0 else YELLOW

        while True:
            key, mirrored = to_key(board, piece)
            if key not in Q:
                Q[key] = [0.0] * COLS

            col = select_action(Q, board, piece, epsilon, lookahead=lookahead)
            kc = key_col(col, mirrored)

            board_next, reward, done = env.step(col, piece)

            if done:
                target = reward
            else:
                nxt = other(piece)
                nkey, nmirrored = to_key(board_next, nxt)
                nq = Q.get(nkey)
                if nq is None:
                    best_next = 0.0
                else:
                    best_next = max(nq[key_col(c, nmirrored)] for c in valid_cols(board_next))
                target = reward - gamma * best_next

            Q[key][kc] += eta * (target - Q[key][kc])

            if done:
                break
            board, piece = board_next, nxt

        if log_every and (ep + 1) % log_every == 0:
            print(f"  episode {ep + 1}/{episodes}  epsilon={epsilon:.3f}  states={len(Q)}")
        
        if eval_every and (ep + 1) % eval_every == 0:
            r = evaluate_vs_random(Q, games=eval_games, lookahead=False)
            if history is not None:
                history.append((ep + 1, r["win"] / eval_games, r["loss"] / eval_games, r["draw"] / eval_games))
            print(f"  eval @ {ep + 1}: {r}")
    return Q


def evaluate_vs_random(Q: dict, games: int = 1000) -> dict[str, int]:
    """Evaluate the model against a random opponent, alternating colors."""
    results = {"wins": 0, "losses": 0, "draws": 0}
    for game in range(games):
        env = Connect4Board()
        board = env.reset()
        model_piece = RED if game % 2 == 0 else YELLOW
        piece = RED
        while True:
            if piece == model_piece:
                col = select_action(Q, board, piece, epsilon=0.0, lookahead=True)
            else:
                col = random.choice(env.get_valid_moves())
            board, reward, done = env.step(col, piece)
            if done:
                result = "draws" if reward == DRAW_REWARD else (
                    "wins" if piece == model_piece else "losses"
                )
                results[result] += 1
                break
            piece = other(piece)
    return results



# Save / load
def save_q_table(Q: dict, filepath: str = DEFAULT_Q_PATH) -> str:
    parent = os.path.dirname(filepath)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(filepath, "wb") as f:
        pickle.dump(Q, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"Saved Q-table ({len(Q)} states) to '{filepath}'.")
    return filepath


def load_q_table(filepath: str = DEFAULT_Q_PATH) -> dict:
    with open(filepath, "rb") as f:
        if f.read(42).startswith(b"version https://git-lfs.github.com/spec/"):
            raise ValueError(
                f"'{filepath}' is a Git LFS pointer, not a model. "
                "Install Git LFS and run 'git lfs pull', or select a local Q-table."
            )
        f.seek(0)
        Q = pickle.load(f)
    if not isinstance(Q, dict):
        raise ValueError(f"Expected a dict in '{filepath}', got {type(Q).__name__}.")
    print(f"Loaded Q-table ({len(Q)} states) from '{filepath}'.")
    return Q


def get_q_table_interactive(default_path: str = DEFAULT_Q_PATH, **train_kwargs) -> dict:
    """Ask the user whether to load an existing Q-table or train a new one."""
    while True:
        choice = input("\nChoose mode: [L]oad stored Q-table to play/evaluate, or [T]rain anew: ").strip().lower()

        if choice in {"l", "load"}:
            raw_path = input(f"Enter path to Q-table file [press Enter for '{default_path}']: ").strip()
            filepath = raw_path if raw_path else default_path
            if not os.path.isfile(filepath):
                print(f"File not found: '{filepath}'. Try again or choose [T]rain anew.")
                continue
            try:
                return load_q_table(filepath)
            except Exception as exc:
                print(f"Failed to load '{filepath}': {exc}")
                continue

        if choice in {"t", "train"}:
            Q = train_q_learning_connect_4(**train_kwargs)
            raw_save = input(f"Dump trained Q-table to file? [press Enter for '{default_path}', or 'n' to skip]: ").strip()
            if raw_save.lower() not in {"n", "no"}:
                save_q_table(Q, raw_save if raw_save else default_path)
            return Q

        print("Please enter 'L' to load or 'T' to train.")


# Play
def play_against_model(Q: dict, human_piece: int = RED, start_piece: int = RED, epsilon: float = 0.0) -> None:
    """Interactive CLI loop to play Connect 4 against a trained Q-table."""
    env = Connect4Board()
    board = env.reset()
    piece = start_piece
    model_piece = other(human_piece)

    human_label = "RED (R)" if human_piece == RED else "YELLOW (Y)"
    model_label = "RED (R)" if model_piece == RED else "YELLOW (Y)"
    print(f"\nStarting Connect 4! You are {human_label}; Model is {model_label}.")
    env.print_board()

    for _ in range(MAX_MOVES_FOR_CONNECT_4):
        valid = env.get_valid_moves()
        if not valid:
            print("No valid moves left. Draw!")
            return

        if piece == human_piece:
            shown = [c + 1 for c in valid]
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
                if col not in valid:
                    print(f"Column {col + 1} is invalid or full. Choose from {shown}.")
                    continue
                break
        else:
            col = select_action(Q, board, piece, epsilon, lookahead=True)
            print(f"Model ({model_label}) drops in column {col + 1}.")

        board, reward, done = env.step(col, piece)
        env.print_board()

        if done:
            if reward == WIN_REWARD:
                who = "You win!" if piece == human_piece else "Model wins!"
                print(f"{who} ({'R' if piece == RED else 'Y'} got 4-in-a-row)")
            else:
                print("Board is full — Draw!")
            return

        piece = other(piece)

    print("Reached max moves — Draw!")


if __name__ == "__main__":
    random.seed(42)
    np.random.seed(42)

    Q_table = get_q_table_interactive(
        default_path=DEFAULT_Q_PATH,
        episodes=200000,
        eta=0.2,
        gamma=0.95,
        eps_start=0.3,
        eps_min=0.05,
        decay_fraction=0.8,
        lookahead=False,
    )

    print("\nEvaluating vs a random player (1000 games)...")

    # Play as RED (first move). Pass human_piece=YELLOW, start_piece=RED to play second.
    play_against_model(Q_table, human_piece=RED, start_piece=RED, epsilon=0.0)