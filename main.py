from utils.board import *
from minmax.minmax_algo import *
from RL.RL_runner import *

Q_TABLE_PATH = DEFAULT_Q_PATH


def ask_int(prompt, default, low, high):
    """Ask for an integer in [low, high]; Enter keeps the default."""
    while True:
        raw = input(f"{prompt} [{low}-{high}, Enter for {default}]: ").strip()
        if not raw:
            return default
        try:
            value = int(raw)
        except ValueError:
            print("Please enter a number.")
            continue
        if low <= value <= high:
            return value
        print(f"Please enter a number between {low} and {high}.")


def ask_side():
    """Ask whether the human wants to move first. Returns the human's piece."""
    while True:
        raw = input("Play as [R]ed (moves first) or [Y]ellow (moves second)? [Enter for R]: ").strip().lower()
        if raw in {"", "r", "red"}:
            return RED
        if raw in {"y", "yellow"}:
            return YELLOW
        print("Please enter 'R' or 'Y'.")


def menu_selection():
    """Print the menu and return the validated choice as a string."""
    print()
    print("========== Connect 4 ==========")
    print("1. Play against the RL model")
    print("2. Play against Minimax")
    print("3. Compare RL vs Minimax")
    print("4. RL vs Random player")
    print("5. Minimax vs Random player")
    print("6. Quit")
    while True:
        choice = input("Select an option [1-6]: ").strip()
        if choice in {"1", "2", "3", "4", "5", "6"}:
            return choice
        print("Please enter a number from 1 to 6.")


def menu():
    Q_table = None  # loaded or trained once, then reused

    while True:
        choice = menu_selection()

        if choice == "1":
            if Q_table is None:
                Q_table = get_q_table_interactive(default_path=Q_TABLE_PATH)
            human = ask_side()
            # RED always moves first
            play_against_model(Q_table, human_piece=human, start_piece=RED)

        elif choice == "2":
            depth = ask_int("Minimax search depth", 4, 1, 4)
            human = ask_side()
            play_against_minimax(depth=depth, human_piece=human, start_piece=RED)

        elif choice == "3":
            from compare import compare_agents, rl_self_play

            if Q_table is None:
                Q_table = get_q_table_interactive(default_path=Q_TABLE_PATH)
            depth = ask_int("Minimax search depth", 4, 1, 4)
            games = ask_int("Number of games", 100, 2, 100)
            compare_agents(Q_table, num_games=games, depth=depth)
            rl_self_play(Q_table, num_games=games)

        elif choice == "4":
            from compare import rl_vs_random

            if Q_table is None:
                Q_table = get_q_table_interactive(default_path=Q_TABLE_PATH)
            games = ask_int("Number of games", 100, 2, 100)
            rl_vs_random(Q_table, num_games=games)

        elif choice == "5":
            from compare import minimax_vs_random

            depth = ask_int("Minimax search depth", 4, 1, 4)
            games = ask_int("Number of games", 100, 2, 100)
            minimax_vs_random(num_games=games, depth=depth)
        
        else:
            print("Goodbye!")
            return


if __name__ == "__main__":
    menu()