"""Build the clean tables in data/clean/ from nflverse play-by-play.

Run from the project_glaser folder:  python src/build_features.py

Inputs
  data/raw/team_game_features_original.csv   my Milestone 4 table (2009-2023, one row per team per game)
  data/raw/pbp/play_by_play_YYYY.parquet     nflverse play-by-play (downloaded the first time, about 350 MB)
  data/raw/games.csv                         nflverse schedule, which holds the pregame spread

Outputs
  data/clean/team_game_features_rebuilt.csv  every season rebuilt from the play-by-play with today's nflverse values
  data/clean/team_game_features.csv          the table the notebook uses:
        2009-2023 rows come from my original file (my EPA and success values),
        2024-2025 rows come from the rebuild (fresh test seasons),
        and the spread and nflfastR win probability columns are added to every row.
"""
import os
import urllib.request
import numpy as np
import pandas as pd

PBP = "https://github.com/nflverse/nflverse-data/releases/download/pbp/play_by_play_{}.parquet"
GAMES = "https://raw.githubusercontent.com/nflverse/nfldata/master/data/games.csv"
SEASONS = range(2009, 2026)
COLS = ["game_id", "season", "week", "season_type", "home_team", "away_team", "posteam",
        "game_half", "play_type", "epa", "success", "play_id", "order_sequence",
        "total_home_score", "total_away_score", "home_score", "away_score",
        "home_wp", "vegas_home_wp"]
CORE = ["game_id", "season", "week", "team", "home_team", "away_team", "is_home",
        "rush_att", "rush_success", "rush_epa_pp", "pass_att", "pass_success", "pass_epa_pp",
        "rush_success_vs_avg", "rush_share", "ht_diff", "win"]
EXTRA = ["spread", "nflfastr_wp", "nflfastr_vegas_wp"]


def fetch(url, path):
    if not os.path.exists(path):
        urllib.request.urlretrieve(url, path)
    return path


def season_rows(year, spreads):
    pbp = pd.read_parquet(fetch(PBP.format(year), f"data/raw/pbp/play_by_play_{year}.parquet"), columns=COLS)
    pbp = pbp[pbp.season_type == "REG"].sort_values(["game_id", "order_sequence"])
    games = pbp.groupby("game_id")[["season", "week", "home_team", "away_team",
                                    "home_score", "away_score"]].first()
    games = games[games.home_score != games.away_score]          # drop ties

    # Score and win probabilities at the first play of the second half
    second = pbp[(pbp.game_half == "Half2") & pbp.play_type.isin(["run", "pass", "kickoff"])]
    start = second.groupby("game_id").head(1).set_index("game_id")
    scrim = second[second.play_type.isin(["run", "pass"])].groupby("game_id").head(1).set_index("game_id")
    games["ht_home"] = start.total_home_score
    games["ht_away"] = start.total_away_score
    games["wp_home"] = scrim.home_wp
    games["vegas_wp_home"] = scrim.vegas_home_wp
    games["spread_home"] = spreads.reindex(games.index)          # positive = home favored

    plays = pbp[(pbp.game_half == "Half1") & pbp.play_type.isin(["run", "pass"])
                & pbp.epa.notna() & pbp.posteam.notna()]
    agg = plays.groupby(["game_id", "posteam", "play_type"]).agg(
        att=("epa", "size"), epa_pp=("epa", "mean"), success=("success", "mean")).unstack()
    agg.columns = [f"{'rush' if kind == 'run' else 'pass'}_{stat}" for stat, kind in agg.columns]

    rows = []
    for is_home, side, other in [(1, "home", "away"), (0, "away", "home")]:
        t = games.reset_index()
        t["team"] = t[f"{side}_team"]
        t["is_home"] = is_home
        t["win"] = (t[f"{side}_score"] > t[f"{other}_score"]).astype(int)
        t["ht_diff"] = t[f"ht_{side}"] - t[f"ht_{other}"]
        t["nflfastr_wp"] = t.wp_home if is_home else 1 - t.wp_home
        t["nflfastr_vegas_wp"] = t.vegas_wp_home if is_home else 1 - t.vegas_wp_home
        t["spread"] = t.spread_home if is_home else -t.spread_home
        rows.append(t)
    out = pd.concat(rows).merge(agg, left_on=["game_id", "team"], right_index=True, how="left")
    return out


def add_derived(df):
    """rush_share and rush_success_vs_avg, defined the same way as in my Milestone 4 table."""
    df = df.sort_values(["team", "season", "week"]).copy()
    df["rush_share"] = df.rush_att / (df.rush_att + df.pass_att)
    prior = df.groupby(["team", "season"]).rush_success.transform(lambda s: s.shift(1).expanding().mean())
    df["rush_success_vs_avg"] = (df.rush_success - prior).fillna(0)
    return df


if __name__ == "__main__":
    os.makedirs("data/raw/pbp", exist_ok=True)
    os.makedirs("data/clean", exist_ok=True)
    spreads = pd.read_csv(fetch(GAMES, "data/raw/games.csv")).set_index("game_id").spread_line
    rebuilt = pd.concat([season_rows(y, spreads) for y in SEASONS])
    rebuilt = add_derived(rebuilt).sort_values(["game_id", "is_home"]).reset_index(drop=True)
    rebuilt[CORE + EXTRA].to_csv("data/clean/team_game_features_rebuilt.csv", index=False)

    orig = pd.read_csv("data/raw/team_game_features_original.csv")
    extras = rebuilt[["game_id", "team"] + EXTRA]
    old = orig.merge(extras, on=["game_id", "team"], how="left", validate="one_to_one")
    new = rebuilt[rebuilt.season >= 2024][CORE + EXTRA]
    final = pd.concat([old[CORE + EXTRA], new]).sort_values(["game_id", "is_home"]).reset_index(drop=True)
    final.to_csv("data/clean/team_game_features.csv", index=False)
    print(len(old), "original rows,", len(new), "new rows,", len(final), "rows written")
    print("missing values per column:\n", final.isna().sum()[lambda s: s > 0])
