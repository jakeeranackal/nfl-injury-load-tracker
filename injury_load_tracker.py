"""
NFL Injury Load Tracker
========================
Computes weekly player load scores from snap counts, injury reports,
and schedule context. Flags players at elevated soft-tissue injury risk.

Usage:
    python injury_load_tracker.py                # fetches live data
    python injury_load_tracker.py --use-sample   # runs on cached data
"""

import argparse
import warnings
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

SEASONS = [2021, 2022, 2023, 2024]

HIGH_RISK_THRESHOLD   = 75
MEDIUM_RISK_THRESHOLD = 50

SKILL_POSITIONS = {"WR", "RB", "TE", "CB", "S", "LB", "DE", "EDGE"}


@dataclass
class PlayerLoadFlag:
    player_name: str
    position: str
    team: str
    season: int
    week: int
    load_score: float
    risk_tier: str
    snap_pct: float
    snap_trend: float
    days_rest: int
    injury_status: str
    age: Optional[float]


def load_data(use_sample: bool = False) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if use_sample:
        snaps    = pd.read_csv("data/snap_counts.csv",   low_memory=False)
        injuries = pd.read_csv("data/injuries.csv",      low_memory=False)
        rosters  = pd.read_csv("data/rosters.csv",       low_memory=False)
        return snaps, injuries, rosters

    try:
        import nfl_data_py as nfl
    except ImportError:
        raise SystemExit("Install nfl_data_py: pip install nfl_data_py")

    print(f"Fetching snap counts, injuries, rosters for {SEASONS}...")
    snaps    = nfl.import_snap_counts(SEASONS)
    injuries = nfl.import_injuries(SEASONS)
    rosters  = nfl.import_rosters(SEASONS)

    snaps.to_csv("data/snap_counts.csv",   index=False)
    injuries.to_csv("data/injuries.csv",   index=False)
    rosters.to_csv("data/rosters.csv",     index=False)
    return snaps, injuries, rosters


def _injury_status_score(status: str) -> float:
    status = str(status).lower()
    if "out" in status:        return 1.0
    if "doubtful" in status:   return 0.85
    if "questionable" in status: return 0.60
    if "limited" in status:    return 0.45
    return 0.0


def _age_factor(age: Optional[float]) -> float:
    if age is None or np.isnan(age):
        return 0.5
    if age >= 32: return 1.0
    if age >= 30: return 0.7
    if age >= 28: return 0.4
    return 0.2


def _days_rest_score(days: int) -> float:
    if days <= 4:  return 1.0   # Thursday game short week
    if days <= 5:  return 0.70
    if days <= 6:  return 0.35
    if days >= 14: return 0.40  # long layoff — rust/deconditioning
    return 0.0


def compute_load_scores(
    snaps: pd.DataFrame,
    injuries: pd.DataFrame,
    rosters: pd.DataFrame,
) -> pd.DataFrame:
    snap_cols = ["player_id", "player_name", "position", "team", "season", "week", "offense_pct", "defense_pct"]
    available = [c for c in snap_cols if c in snaps.columns]
    df = snaps[available].copy()

    df["snap_pct"] = df.get("offense_pct", df.get("defense_pct", pd.Series(0, index=df.index))).fillna(0)

    # L3-week snap trend per player
    df = df.sort_values(["player_id", "season", "week"])
    df["snap_trend"] = (
        df.groupby("player_id")["snap_pct"]
        .transform(lambda x: x.rolling(3, min_periods=1).mean().shift(1))
        .fillna(df["snap_pct"])
    )
    df["snap_delta"] = (df["snap_pct"] - df["snap_trend"]).clip(0, 100)

    # Merge injury report status
    if "player_id" in injuries.columns and "report_status" in injuries.columns:
        inj = injuries[["player_id", "season", "week", "report_status"]].copy()
        df = df.merge(inj, on=["player_id", "season", "week"], how="left")
    else:
        df["report_status"] = ""

    # Merge age from rosters
    if "player_id" in rosters.columns and "birth_date" in rosters.columns:
        roster_age = rosters[["player_id", "birth_date"]].drop_duplicates("player_id")
        roster_age["age"] = (pd.Timestamp("today") - pd.to_datetime(roster_age["birth_date"], errors="coerce")).dt.days / 365.25
        df = df.merge(roster_age[["player_id", "age"]], on="player_id", how="left")
    else:
        df["age"] = np.nan

    # Days rest (approximate from week number; week 1 = full rest)
    df["days_rest"] = np.where(df["week"] == 1, 21, 7)
    # Approximate Thursday games: weeks where snap counts are small across teams
    # (we don't have schedule data here — default 7 for all)

    # Compute load score
    w_snap    = 0.35
    w_trend   = 0.25
    w_rest    = 0.20
    w_injury  = 0.15
    w_age     = 0.05

    df["load_score"] = (
        w_snap   * df["snap_pct"]
        + w_trend  * df["snap_delta"]
        + w_rest   * df["days_rest"].apply(_days_rest_score) * 100
        + w_injury * df["report_status"].apply(_injury_status_score) * 100
        + w_age    * df["age"].apply(_age_factor) * 100
    ).clip(0, 100)

    df["risk_tier"] = pd.cut(
        df["load_score"],
        bins=[-1, MEDIUM_RISK_THRESHOLD, HIGH_RISK_THRESHOLD, 101],
        labels=["LOW", "MEDIUM", "HIGH"],
    )

    return df


class InjuryLoadTracker:
    def __init__(self):
        self._df: Optional[pd.DataFrame] = None

    def fit(self, years: list[int] = SEASONS, use_sample: bool = False) -> None:
        snaps, injuries, rosters = load_data(use_sample=use_sample)
        self._df = compute_load_scores(snaps, injuries, rosters)
        print(f"Loaded {len(self._df):,} player-week records.")

    def get_risk_flags(self, season: int, week: int) -> pd.DataFrame:
        if self._df is None:
            raise RuntimeError("Call fit() first.")
        mask = (self._df["season"] == season) & (self._df["week"] == week)
        return self._df[mask].sort_values("load_score", ascending=False)

    def player_history(self, player_name: str, season: int) -> pd.DataFrame:
        if self._df is None:
            raise RuntimeError("Call fit() first.")
        mask = (
            self._df["player_name"].str.lower().str.contains(player_name.lower())
            & (self._df["season"] == season)
        )
        return self._df[mask].sort_values("week")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--use-sample", action="store_true")
    parser.add_argument("--season",     type=int, default=2024)
    parser.add_argument("--week",       type=int, default=12)
    args = parser.parse_args()

    tracker = InjuryLoadTracker()
    tracker.fit(use_sample=args.use_sample)

    flags = tracker.get_risk_flags(season=args.season, week=args.week)
    high  = flags[flags["risk_tier"] == "HIGH"]
    print(f"\nWeek {args.week} {args.season} — HIGH risk players ({len(high)}):")
    display_cols = [c for c in ["player_name", "position", "team", "load_score", "snap_pct", "report_status"] if c in high.columns]
    print(high[display_cols].to_string(index=False))


if __name__ == "__main__":
    main()
