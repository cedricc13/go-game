# Go AI — MCTS + CNN Player for 8x8 Go

A tournament-ready Go AI combining Monte Carlo Tree Search (MCTS) with a lightweight CNN evaluator. Includes multiple player variants, a referee/CLI runner, and a Jupyter visualization notebook.

## Features
- Hybrid CNN + MCTS player (`myPlayerCNN`) with time-based search (1% of total 30 min)
- Baselines: `myPlayer`, `randomPlayer`, plus experimental `myPlayercesar*`
- Referee runners for CLI and Notebook, with logging and illegal-move safeguards
- Clean export (no large binaries or envs), ready for GitHub

## Repository Layout
- `go-package/`
  - `myPlayerCNN.py` — Hybrid CNN + MCTS player (strongest)
  - `myPlayer.py` — MCTS-based baseline player
  - `randomPlayer.py` — Random baseline
  - `Goban.py` — Board rules/engine (8x8 variant used here)
  - `TPGO_utils.py` — CNN model (`GoEval`) + tensor utilities
  - `starter-go.py` — Quick CLI match runner
  - `namedGame.py` — CLI referee with richer logs
  - `visualGame.ipynb` — Jupyter match visualizer
  - `submission*/` — Competition submission snapshots
- Top-level: `.gitignore`, `requirements.txt`, this `README.md`

> Note: Model weights (e.g., `GoGoDancer.pth`) are not tracked. Place weights in `go-package/` when needed.

## Setup
1) Use Python 3.10 (recommended)
```bash
python3.10 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

2) (Optional) Put CNN weights in place
- Copy your `GoGoDancer.pth` into `go-package/` to enable CNN evaluation.
- The player auto-selects device (Apple `mps` if available, else CPU).

## Run Matches (CLI)
From the repo root or `go-package/`:
```bash
# Strong vs baseline
python go-package/starter-go.py myPlayerCNN myPlayer

# Any pair of players by module name (class must be `myPlayer` inside the module)
python go-package/starter-go.py randomPlayer myPlayerCNN
```
- Black is the first argument; White is the second.
- Logs include the referee board, legal moves, and players’ prints.

## Visualize in Jupyter
```bash
# In a terminal (venv active)
jupyter notebook go-package/visualGame.ipynb
```
Then set `classNames` inside the notebook (e.g., `['myPlayerCNN', 'myPlayer']`) and run the cells to watch the game.

## Time Management
- The hybrid player searches up to 1% of the total 30 minutes per move (~18s).
- It tracks the best move found so far and plays it when time is up.

## Troubleshooting
- NumPy binary mismatch error: downgrade to `<2` if a native module was compiled against 1.x
  ```bash
  pip install "numpy<2"
  ```
- Torch install issues on macOS: prefer Python 3.10 and CPU or MPS wheels.
- Illegal move: players have extra checks and fallbacks; ensure both sides sync their internal boards after each push.
- Notebook logs: player output is captured and echoed after each move in the referee.

## Notes
- This export intentionally excludes environments, large binaries, and model files.
- The code is for academic purposes (project/tournament); tune as needed for board size and time controls.
