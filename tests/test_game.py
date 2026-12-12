import io
import pickle
import runpy
import tempfile
import unittest
from pathlib import Path

from RL import RL_runner
from utils.board import RED, YELLOW


class QTableTests(unittest.TestCase):
    def test_legacy_q_table_does_not_mirror(self):
        board = "0" * 35 + "1000000"
        row = {col: 0.0 for col in range(7)}
        row[1] = 5.0
        self.assertEqual(RL_runner.select_action({board: row}, board, RED, 0), 1)

    def test_current_q_table_uses_mirrored_column(self):
        board = "0" * 35 + "1000000"
        key, mirrored = RL_runner.to_key(board, RED)
        self.assertTrue(mirrored)
        row = [0.0] * 7
        row[5] = 5.0
        self.assertEqual(RL_runner.select_action({key: row}, board, RED, 0), 1)

    def test_yellow_uses_player_perspective(self):
        board = "0" * 35 + "1000000"
        key = RL_runner.get_invert_state(board)
        row = {col: 0.0 for col in range(7)}
        row[2] = 5.0
        self.assertEqual(RL_runner.select_action({key: row}, board, YELLOW, 0), 2)

    def test_evaluate_vs_random_counts_all_games(self):
        results = RL_runner.evaluate_vs_random({}, games=4)
        self.assertEqual(set(results), {"wins", "losses", "draws"})
        self.assertEqual(sum(results.values()), 4)

    def test_lfs_pointer_explains_how_to_fetch_model(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.pkl"
            path.write_text("version https://git-lfs.github.com/spec/v1\n")
            with self.assertRaisesRegex(ValueError, "git lfs pull"):
                RL_runner.load_q_table(str(path))


class BrowserTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.load_model = staticmethod(runpy.run_path("app.py")["load_model"])

    def test_loads_both_q_table_formats_and_rejects_mixed(self):
        board = "0" * 42
        legacy = {board: {col: 0.0 for col in range(7)}}
        current = {board: [0.0] * 7}
        for model in (legacy, current):
            with self.subTest(model=model):
                self.assertEqual(self.load_model(io.BytesIO(pickle.dumps(model))), model)
        mixed = {**legacy, "0" * 41 + "1": [0.0] * 7}
        with self.assertRaisesRegex(ValueError, "mix"):
            self.load_model(io.BytesIO(pickle.dumps(mixed)))

    def test_rejects_pickled_classes(self):
        with self.assertRaises(pickle.UnpicklingError):
            self.load_model(io.BytesIO(pickle.dumps(eval)))

    def test_human_move_gets_model_response(self):
        from streamlit.testing.v1 import AppTest

        app = AppTest.from_file("app.py", default_timeout=30).run()
        app.session_state.q_table = {}
        app.session_state.game_board = "0" * 42
        app.session_state.human_piece = RED
        app.session_state.current_piece = RED
        app.session_state.game_result = None
        app.run()
        next(button for button in app.button if button.label == "0").click().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.session_state.game_board.count("1"), 1)
        self.assertEqual(app.session_state.game_board.count("2"), 1)


if __name__ == "__main__":
    unittest.main()
