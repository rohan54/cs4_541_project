
Use python 3 to run this code. You can run the code by executing the following command in your terminal:

```bash
python3 -m minmax.main
```

```bash
python3 -m RL.RL_runner
```

To run the browser demo, serve the repository over HTTP:

```bash
python3 -m http.server 8000
```

Open http://localhost:8000/, load a pre-trained `.pkl` Q-table, and start a game. Select a color
and click **New game** to change sides. Only load files from trusted sources.
Game state is kept in the browser session.