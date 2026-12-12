
Use Python 3 to run this code. Install NumPy for the CLI and comparison tools.
The default Q-table is stored with Git LFS; after installing Git LFS, run:

```bash
git lfs install
git lfs pull
```

To play against the RL model or Minimax, or compare the agents, run:

```bash
python3 main.py
```

To run the RL training and evaluation program directly:

```bash
python3 -m RL.RL_runner
```

If you already have a Q-table locally, enter its path when prompted. Both
current and older dictionary-based Q-tables are supported.

To run the browser demo, serve the repository over HTTP:

```bash
python3 -m http.server 8000
```

Open http://localhost:8000/, load a pre-trained `.pkl` Q-table, and start a game. Click **New game** to reset. Only load files from trusted sources.
Game state is kept in the browser session.