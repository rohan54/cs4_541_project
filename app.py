import math
import pickle

import streamlit as st

from RL import RL_runner
from utils.board import COLS, RED, YELLOW, str2grid


class QTableUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        raise pickle.UnpicklingError("Pickle files containing classes or functions are not supported.")


def load_model(uploaded_file):
    data = QTableUnpickler(uploaded_file).load()
    if not isinstance(data, dict):
        raise ValueError("The model must be a Q-table dictionary.")

    for board, actions in data.items():
        if not isinstance(board, str) or len(board) != 42 or any(cell not in "012" for cell in board):
            raise ValueError("The model contains an invalid board state.")
        if not isinstance(actions, dict) or set(actions) != set(range(COLS)):
            raise ValueError("Each board state must contain values for all seven columns.")
        for col, value in actions.items():
            if type(col) is not int:
                raise ValueError("Column numbers must be integers.")
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError("Q-values must be finite numbers.")
    return data


def reset_game(human_piece):
    st.session_state.game_board = RL_runner.Connect4Board().board
    st.session_state.human_piece = human_piece
    st.session_state.current_piece = RED
    st.session_state.game_result = None


def make_move(col, piece):
    env = RL_runner.Connect4Board()
    env.board = st.session_state.game_board
    board, reward, done = env.step(col, piece)
    st.session_state.game_board = board
    if reward:
        st.session_state.game_result = (
            "You win!" if piece == st.session_state.human_piece else "Model wins!"
        )
    elif done:
        st.session_state.game_result = "Draw!"
    else:
        st.session_state.current_piece = YELLOW if piece == RED else RED


st.title("Connect 4 RL")

uploaded_file = st.file_uploader("Load a Q-table (PKL)", type="pkl")
st.caption("Only load files from a trusted source.")
if st.button("Load model", disabled=uploaded_file is None):
    try:
        q_table = load_model(uploaded_file)
    except (ValueError, UnicodeDecodeError, OverflowError, pickle.UnpicklingError, EOFError, TypeError, AttributeError) as exc:
        st.error(f"Could not load model: {exc}")
    else:
        st.session_state.q_table = q_table
        reset_game(RED)
        st.success(f"Loaded {len(q_table)} board states.")

if "q_table" in st.session_state:
    st.subheader("Play against the model")
    human_color = st.selectbox("Your color", ("Red (first)", "Yellow (second)"))
    if st.button("New game"):
        reset_game(RED if human_color == "Red (first)" else YELLOW)

    if st.session_state.game_result is None and st.session_state.current_piece != st.session_state.human_piece:
        board = st.session_state.game_board
        model_state = board if st.session_state.current_piece == RED else RL_runner.get_invert_state(board)
        col = RL_runner.choose_action_connect_4(st.session_state.q_table, model_state, epsilon=0.0)
        make_move(col, st.session_state.current_piece)

    symbols = {0: (".", "gray"), RED: ("R", "red"), YELLOW: ("Y", "#b58900")}
    cells = []
    for row in str2grid(st.session_state.game_board):
        for cell in row:
            symbol, color = symbols[cell]
            cells.append(f'<span style="color: {color}">{symbol}</span>')
    cells.extend(f"<span>{col}</span>" for col in range(COLS))
    st.markdown(
        '<div style="display: grid; grid-template-columns: repeat(7, 2rem); '
        'text-align: center; font-family: monospace; font-size: 1.25rem">'
        + "".join(cells)
        + "</div>",
        unsafe_allow_html=True,
    )

    if st.session_state.game_result:
        st.success(st.session_state.game_result)
    else:
        env = RL_runner.Connect4Board()
        env.board = st.session_state.game_board
        valid_moves = env.get_valid_moves()
        columns = st.columns(COLS)
        for col, column in enumerate(columns):
            if column.button(str(col), disabled=col not in valid_moves):
                make_move(col, st.session_state.human_piece)
                st.rerun()
else:
    st.info("Load a Q-table to play.")
