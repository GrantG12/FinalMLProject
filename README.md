# Predicting NFL Winners at Halftime
Grant Glaser

## Overview
Coaches argue about whether to establish the run or lean on efficient passing. I turned that into a prediction problem: how well do first-half numbers predict the winner, and does pass or rush efficiency add anything once the halftime score is known?

## Aims
1. Find the best out-of-sample win probabilities from first-half information and each team's earlier games.
2. Compare my model with nflfastR's halftime win probability and the pregame spread.
3. Test whether pass or rush efficiency matters, and whether it matters more in close games.

## Data
Source: public nflverse play-by-play and schedule data. The final table has 8,836 team-game rows (4,418 games, 2009-2025). The 2009-2023 rows are from my own table, and 2024-2025 are a fresh test.
- `data/clean/team_game_features.csv`: the table the notebook uses
- `data/clean/team_game_features_rebuilt.csv`: all seasons rebuilt from play-by-play
- `data/raw/team_game_features_original.csv`: my Milestone 4 table

## Methods
Walk-forward validation (train on earlier seasons, score the next one). I compared logistic regression, boosted trees, XGBoost and a random forest, plus benchmarks. Tests use an exact McNemar test and game-level bootstrap intervals.

## Results
The halftime score does nearly all of the work. My final logistic regression beats score-only by a small amount and matches nflfastR's win probability. Score plus the pregame spread beats every box score model. Pass and rush efficiency add no gain I can detect. The 80% precision and 75% recall target is not met.

## Run it
`pip install -r src/requirements.txt`, then open `results/process_notebook.ipynb`.
