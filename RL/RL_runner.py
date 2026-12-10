import random
import numpy as np
import matplotlib.pyplot as plt
from utils.board import *
import os
import pickle

MAX_MOVES_FOR_CONNECT_4 = 42
DEFAULT_Q_PATH = "connect4_q_table.pkl"


class Connect4Board:
    """Connect 4 board representation and game logic."""

    def __init__(self):
        self.board = grid2str(create_board())

    def reset(self)-> str:
        """Reset the board to an empty state."""
        self.board = grid2str(create_board())
        return self.board

    def print_board(self):
        print_board(str2grid(self.board))

    def is_full(self) -> bool:
        """Check if the board is full."""
        return is_board_full(str2grid(self.board))

    def get_valid_moves(self)-> list[int]:
        return get_valid_moves(str2grid(self.board))

    def drop_piece(self, col, piece)-> bool:
        grid = str2grid(self.board)
        success = drop_piece(grid, col, piece)
        self.board = grid2str(grid)
        return success

    def check_winner(self, piece)-> bool:
        return check_winner(str2grid(self.board), piece)

    def step(self, picked_col: int, piece: int) -> tuple[str, float]:
        """Execute action and return (next_state, reward)."""
        reward = 0.0

        if picked_col < 0 or picked_col >= COLS:
            raise ValueError(f"Invalid action: {picked_col}. Must be between 0 and {COLS - 1}.")

        # Drop the piece for the current player
        success = self.drop_piece(picked_col, piece)

        if not success:
            raise ValueError(f"Column {picked_col} is full. Cannot drop piece.")

        if self.check_winner(piece):
            # Reward for winning, same for both players since we are sharing the Q state between the two players, and
            # we are updating flipped state row in Q for opponent's turn
            reward = 10.0
        elif self.is_full():
            reward = 0.0  # No reward for draw
        else:
            reward = -1.0  # Small penalty for each move

        return self.board, reward


def get_invert_state(board: str) -> str:
    """
    Return the inverted state of the board, swapping RED and YELLOW pieces.
    This is useful for evaluating the board from the perspective of the opponent.
    """
    grid = str2grid(board)
    inverted_board = [[YELLOW if cell == RED else RED if cell == YELLOW else EMPTY for cell in row] for row in grid]
    return grid2str(inverted_board)

def choose_action_connect_4(Q: dict, board: str, epsilon: float) -> int:
    """
    Epsilon-greedy action selection with random tie-breaking among max Q-values.
    Selects best action for current state using Q-values
    """
    grid = str2grid(board)
    valid_moves = get_valid_moves(grid)
    if not valid_moves:
        raise ValueError("No valid moves available.")

    # initialize Q-values for unseen state
    if board not in Q:
        Q[board] = {col: 0.0 for col in range(COLS)}  # Initialize Q-values for unseen state

    # helps with exploration
    if random.random() < epsilon:
        return random.choice(valid_moves)

    # Get the Q-values for the current board state, defaulting to 0.0 for unseen states
    row_q = Q[board]
    max_q = max(row_q[col] for col in valid_moves)
    best_actions = [col for col in valid_moves if row_q[col] == max_q]
    return random.choice(best_actions)

def train_q_learning_connect_4(
        episodes: int = 5000,
        steps_per_episode: int = MAX_MOVES_FOR_CONNECT_4,
        eta: float = 0.2,# step size: A large η takes bigger steps per update (faster, riskier); a small η takes smaller, steadier steps.
        gamma: float = 0.9,# discount factor: diff in importance between future and present rewards.  A γ near 0 makes the agent short-sighted (focused on immediate reward), while a γ closer to 1 makes it value long-term returns more heavily.
        eps_start: float = 0.3,
        decay_interval: int = 50,
        eps_step_decay: float = 0.002,
) -> tuple[dict, list[list[float]]]:
    """Train Q-matrix using one-step off-policy Q-learning."""
    env = Connect4Board()
    Q = {} # dict mapping any possible state of connect 4 to a list of Q-values for each action
    # note: the state space is huge, so we will only store states that we have seen during training
    # key is board state: for ex key: 000000000000000001000000100000010000001000
    # value is list of Q-values for each action:
    # [Q[s][picked_col=0], Q[s][picked_col=1], Q[s][picked_col=2], Q[s][picked_col=3], Q[s][picked_col=4], Q[s][picked_col=5], Q[s][picked_col=6]]
    episode_rewards = [[], []]
    epsilon = eps_start
    start_piece = RED  # Start with RED piece for training
    for episode in range(1, episodes + 1):
        piece = start_piece
        # Decrease epsilon every `decay_interval` episodes until reaching 0
        if episode > 1 and (episode - 1) % decay_interval == 0:
            epsilon = max(0.0, epsilon - eps_step_decay)

        s_board = env.reset()
        total_reward = [0.0,0.0]

        for _ in range(steps_per_episode):
            # opposite player will read board as inverted
            current_state = s_board if piece == start_piece else get_invert_state(s_board)
            # suggest best action assuming its always starting piece, hence use invert for opposition
            picked_col = choose_action_connect_4(Q, current_state, epsilon)
            # execute the action and get the next state and reward
            s_board_next, reward = env.step(picked_col, piece)

            # next state of interest is inverted for start player, as chance is now with opposition
            next_state_of_interest = get_invert_state(s_board_next) if piece == start_piece else s_board_next
            # reward is positive for both player , opposition,  with assumption opposition will use it to update Q values for inverted state row
            r_total_step = reward

            if next_state_of_interest not in Q:
                Q[next_state_of_interest] = {col: 0.0 for col in range(COLS)}  # Initialize Q-values for unseen state

            # Q(s, a) <- Q(s, a) + eta * (reward - gamma * max_a' Q(s', a') - Q(s, a))
            # negative sign with gamma because we are sharing Q state between the two players, next turn is of opponent,
            # so the opponent's reward will be our loss
            # Instead of negative, can we use min_a? No, min won't help, as opponent is assumed to be smart and
            # will always choose the best move for them,
            # so we need to incur the upcoming loss while maximizing our own reward
            if reward == 10 or reward == 0:
                # game over, no need to look for next state, as it will be a terminal state
                best_next_q = 0.0
            else:
                best_next_q = max(Q[next_state_of_interest].values(), default=0.0)
            Q[current_state][picked_col] += eta * (r_total_step - gamma * best_next_q - Q[current_state][picked_col])

            total_reward[0 if piece is start_piece else 1] += r_total_step
            # update actual change in board, no need to jump to inverted board
            s_board = s_board_next
            if reward == 10 or reward == 0: # game over when won or board full
                break
            piece = YELLOW if piece == RED else RED

        episode_rewards[0 if piece is start_piece else 1].append(total_reward[0 if piece is start_piece else 1])

    return Q, episode_rewards

def test_q_learning_connect_4(
        Q: dict,
        episodes: int = 5000,
        steps_per_episode: int = MAX_MOVES_FOR_CONNECT_4,
        epsilon: float = 0.1,
) -> tuple[list[float], list[float], list[list[float]]]:
    """Evaluate trained Q-matrix with fixed epsilon."""
    env = Connect4Board()
    test_rewards =  [[], []]
    start_piece = RED  # Start with RED piece for training

    for _ in range(episodes):
        piece = start_piece
        s_board = env.reset()
        total_reward = [0.0,0.0]
        for _ in range(steps_per_episode):
            current_state = s_board if piece == start_piece else get_invert_state(s_board)
            picked_col = choose_action_connect_4(Q, current_state, epsilon)
            s_board_next, reward = env.step(picked_col, piece)
            total_reward[0 if piece is start_piece else 1] += reward
            s_board = s_board_next
            if reward == 10 or reward == 0: # game over when won or board full
                break
            piece = YELLOW if piece == RED else RED
        test_rewards[0 if piece is start_piece else 1].append(total_reward[0 if piece is start_piece else 1])

    test_avg = [float(np.mean(test_rewards[0])), float(np.mean(test_rewards[1]))]
    test_std = [float(np.std(test_rewards[0])), float(np.std(test_rewards[1]))]
    return test_avg, test_std, test_rewards

def plot_training_rewards_connect_4(episode_rewards: list[float], sample_every: int = 100, piece_color: str = "Red") -> None:
    """Plot total reward per episode sampled every `sample_every` episodes."""
    sampled_episodes = list(range(sample_every, len(episode_rewards) + 1, sample_every))
    sampled_rewards = [episode_rewards[episode - 1] for episode in sampled_episodes]

    plt.figure(figsize=(8, 4.5))
    plt.plot(sampled_episodes, sampled_rewards, marker="o", markersize=3, linewidth=1.2, label=piece_color, color='red' if piece_color == "Red" else 'yellow')
    plt.title(f"Connect 4 Q-Learning: Training Reward (Every {sample_every} Episodes) - {piece_color}")
    plt.xlabel("Episode")
    plt.ylabel("Total Reward per Episode")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(f"training_reward_{piece_color}.png", dpi=150)
    plt.show()

def save_q_table(Q: dict, filepath: str = DEFAULT_Q_PATH) -> str:
  """Dump the Q-table dictionary to a local file."""
  parent = os.path.dirname(filepath)
  if parent:
    os.makedirs(parent, exist_ok=True)
  with open(filepath, "wb") as f:
    pickle.dump(Q, f, protocol=pickle.HIGHEST_PROTOCOL)
  print(f"Saved Q-table ({len(Q)} states) to '{filepath}'.")
  return filepath


def load_q_table(filepath: str = DEFAULT_Q_PATH) -> dict:
  """Load a previously dumped Q-table dictionary from a local file."""
  with open(filepath, "rb") as f:
    Q = pickle.load(f)
  if not isinstance(Q, dict):
    raise ValueError(f"Expected a dict in '{filepath}', got {type(Q).__name__}.")
  print(f"Loaded Q-table ({len(Q)} states) from '{filepath}'.")
  return Q

def get_q_table_interactive(
    default_path: str = DEFAULT_Q_PATH,
    episodes: int = 30000,
    steps_per_episode: int = MAX_MOVES_FOR_CONNECT_4,
    eta: float = 0.2,
    gamma: float = 0.9,
    eps_start: float = 0.3,
    eps_min: float = 0.05,
    decay_interval: int = 100,
    eps_step_decay: float = 0.001,
) -> tuple[dict, list[list[float]] | None]:
  """Ask user whether to load an existing Q-table or train anew."""
  while True:
    choice = (
        input(
            "\nChoose mode: [L]oad stored Q-table to play/evaluate, or [T]rain"
            " anew: "
        )
        .strip()
        .lower()
    )
    if choice in {"l", "load"}:
      raw_path = input(
          f"Enter path to Q-table file [press Enter for '{default_path}']: "
      ).strip()
      filepath = raw_path if raw_path else default_path
      if not os.path.isfile(filepath):
        print(f"File not found: '{filepath}'. Try again or choose [T]rain anew.")
        continue
      try:
        Q = load_q_table(filepath)
        return Q, None
      except Exception as exc:
        print(f"Failed to load '{filepath}': {exc}")
        continue

    if choice in {"t", "train"}:
      Q, train_rewards = train_q_learning_connect_4(
          episodes=episodes,
          steps_per_episode=steps_per_episode,
          eta=eta,
          gamma=gamma,
          eps_start=eps_start,
          decay_interval=decay_interval,
          eps_step_decay=eps_step_decay,
      )
      # Clamp epsilon floor if using the eps_min pattern
      raw_save = input(
          f"Dump trained Q-table to file? [press Enter for '{default_path}', or"
          " 'n' to skip]: "
      ).strip()
      if raw_save.lower() not in {"n", "no"}:
        save_path = raw_save if raw_save else default_path
        save_q_table(Q, save_path)
      return Q, train_rewards

    print("Please enter 'L' to load or 'T' to train.")

def play_against_model(
    Q: dict,
    human_piece: int = RED,
    start_piece: int = RED,
    epsilon: float = 0.0,
) -> None:
  """Interactive CLI loop to play Connect 4 against a trained Q-table."""
  env = Connect4Board()
  board_str = env.reset()
  piece = start_piece
  model_piece = YELLOW if human_piece == RED else RED

  human_label = "RED (R)" if human_piece == RED else "YELLOW (Y)"
  model_label = "RED (R)" if model_piece == RED else "YELLOW (Y)"
  print(f"\nStarting Connect 4! You are {human_label}; Model is {model_label}.")
  env.print_board()

  for _ in range(MAX_MOVES_FOR_CONNECT_4):
    valid_moves = env.get_valid_moves()
    if not valid_moves:
      print("No valid moves left. Draw!")
      return

    if piece == human_piece:
      while True:
        raw = input(f"Your turn ({human_label}) — choose column {valid_moves}: ").strip()
        if raw.lower() in {"q", "quit", "exit"}:
          print("Game exited.")
          return
        try:
          picked_col = int(raw)
        except ValueError:
          print(f"Please enter an integer column from {valid_moves}.")
          continue
        if picked_col not in valid_moves:
          print(f"Column {picked_col} is invalid or full. Choose from {valid_moves}.")
          continue
        break
    else:
      # Model always evaluates states assuming it is the starting piece (`start_piece`)
      model_state = board_str if piece == start_piece else get_invert_state(board_str)
      picked_col = choose_action_connect_4(Q, model_state, epsilon)
      print(f"Model ({model_label}) drops in column {picked_col}.")

    board_str, reward = env.step(picked_col, piece)
    env.print_board()

    if reward == 10.0:
      winner_text = "You win!" if piece == human_piece else "Model wins!"
      print(f"{winner_text} ({'R' if piece == RED else 'Y'} got 4-in-a-row)")
      return

    if reward == 0.0 or env.is_full():
      print("Board is full — Draw!")
      return

    piece = YELLOW if piece == RED else RED

  print("Reached max moves — Draw!")

if __name__ == "__main__":
    random.seed(42)
    np.random.seed(42)

    Q_table, train_rewards = get_q_table_interactive(
        default_path=DEFAULT_Q_PATH,
        episodes=30000,
        steps_per_episode=MAX_MOVES_FOR_CONNECT_4,
        eta=0.2,
        gamma=0.9,
        eps_start=0.03,
        decay_interval=100,
        eps_step_decay=0.001,
    )
    # # np.set_printoptions(threshold=10000)
    # # print(Q_table)
    #
    # test_avg, test_std, _ = test_q_learning_connect_4(
    #     Q_table,
    #     episodes=5000,
    #     steps_per_episode=MAX_MOVES_FOR_CONNECT_4,
    #     epsilon=0.0,
    # )
    #
    # print(f"Test-Average Red: {test_avg[0]:.2f}")
    # print(f"Test-Average Yellow: {test_avg[1]:.2f}")
    # print(f"Test-Standard-Deviation Red: {test_std[0]:.2f}")
    # print(f"Test-Standard-Deviation Yellow: {test_std[1]:.2f}")
    # plot_training_rewards_connect_4(train_rewards[0], sample_every=100, piece_color="Red")
    # plot_training_rewards_connect_4(train_rewards[1], sample_every=100, piece_color="Yellow")

    # Example: play as RED (first move). Pass human_piece=YELLOW to play second.
    play_against_model(Q_table, human_piece=RED, start_piece=RED, epsilon=0.0)