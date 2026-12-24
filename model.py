"""Toss model for the SCA Development League.

The old app compared raw win rates per ground. That mixes up two things: how
good the teams were, and whether batting first actually helps at that ground.
(Every match at CSC involves the home side, so "bat first wins 88% at CSC" is
mostly a statement about CSC Hurricanes.)

This model separates them. For a match where team A bats first against team C
at ground G, the log-odds that A wins are:

    league_effect + ground_effect[G]          <- does batting first help here?
    + strength[A] - strength[C]               <- who is the better side?
    + order_pref[A] + order_pref[C]           <- do these sides prefer this order?

order_pref[T] is positive when team T does better batting first than chasing.
Every effect is pulled towards zero ("shrinkage"), so a ground with 5 matches
cannot produce a confident call by itself. How hard each group is pulled is
chosen by cross-validation in evaluate.py.

Only numpy and pandas are needed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

SEASON_FILES = {
    "2025": ("data/results.csv", "data/schedule.csv"),
    "2024": ("data/results_2024.csv", "data/schedule_2024.csv"),
}

# Prior standard deviations (log-odds). Chosen by leave-one-out cross-validation
# over a small grid; see evaluate.py and the README for the numbers.
DEFAULT_SCALES = {"strength": 1.0, "ground": 0.5, "order": 0.0}

# The league-wide bat-first effect is left almost free.
LEAGUE_SCALE = 10.0

# How sure the model must be before it makes a call.
STRONG_CALL = 0.75
LEAN_CALL = 0.60


def norm(value) -> str:
    return str(value).strip().upper()


# ── Data ──────────────────────────────────────────────────────────────────────


def _winner(row) -> str | None:
    result = str(row["RESULT"]).upper()
    if "ABANDONED" in result or "FORFEITED" in result:
        return None
    for team in (row["t1"], row["t2"]):
        # "<TEAM> won by ..." - the trailing space stops MARINA CC 1 matching MARINA CC 11.
        if result.startswith(team + " WON"):
            return team
    return None


def load_schedule(path: str, season: str) -> pd.DataFrame:
    schedule = pd.read_csv(path)
    schedule["t1"] = schedule["Team One"].map(norm)
    schedule["t2"] = schedule["Team Two"].map(norm)
    schedule["DATE"] = schedule["Date"].map(norm)
    schedule["Ground"] = schedule["Ground"].map(lambda g: str(g).strip())
    schedule["Season"] = season
    return schedule


def load_season(results_path: str, schedule_path: str, season: str) -> pd.DataFrame:
    """One row per result, with the ground looked up from the schedule.

    Team ONE in the results file is the side that batted first. The schedule can
    list the same fixture in either order, so the lookup tries both.
    """
    results = pd.read_csv(results_path)
    results["t1"] = results["Team ONE"].map(norm)
    results["t2"] = results["TEAM TWO"].map(norm)
    results["DATE"] = results["DATE"].map(norm)

    schedule = load_schedule(schedule_path, season)
    grounds = {}
    for row in schedule.itertuples():
        grounds[(row.t1, row.t2, row.DATE)] = row.Ground
        grounds[(row.t2, row.t1, row.DATE)] = row.Ground
    results["Ground"] = [
        grounds.get((r.t1, r.t2, r.DATE)) for r in results.itertuples()
    ]
    results["Season"] = season
    return results


def load_matches(base: str = "") -> pd.DataFrame:
    """Every result from both seasons, with winner and batting-order columns."""
    frames = [
        load_season(base + results, base + schedule, season)
        for season, (results, schedule) in SEASON_FILES.items()
    ]
    matches = pd.concat(frames, ignore_index=True)
    matches["winner"] = matches.apply(_winner, axis=1)
    matches["valid"] = matches["winner"].notna() & matches["Ground"].notna()
    matches["bat_first_won"] = matches["winner"] == matches["t1"]
    matches["DATE_dt"] = pd.to_datetime(matches["DATE"], format="%m/%d/%Y", errors="coerce")
    return matches


def load_schedules(base: str = "") -> pd.DataFrame:
    return pd.concat(
        [load_schedule(base + schedule, season) for season, (_, schedule) in SEASON_FILES.items()],
        ignore_index=True,
    )


# ── Model ─────────────────────────────────────────────────────────────────────


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _normal_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


@dataclass
class TossCall:
    """What the model says about one fixture, from the point of view of `team`."""

    label: str              # "Bat first", "Lean field first", "No clear edge", ...
    win_if_bat: float       # team's win chance batting first
    win_if_field: float     # team's win chance fielding first
    prob_bat_better: float  # how sure the model is that batting first is the better call
    ground_matches: int     # completed matches at this ground in the data

    @property
    def edge(self) -> float:
        """Win-chance gained by making the recommended call rather than the other one."""
        return abs(self.win_if_bat - self.win_if_field)

    @property
    def confidence(self) -> float:
        return max(self.prob_bat_better, 1.0 - self.prob_bat_better)


@dataclass
class TossModel:
    scales: dict = field(default_factory=lambda: dict(DEFAULT_SCALES))
    teams: list = field(default_factory=list)
    grounds: list = field(default_factory=list)
    coef: np.ndarray | None = None
    cov: np.ndarray | None = None
    ground_counts: dict = field(default_factory=dict)

    # Column layout: [league, ground..., strength..., order...]
    def _col(self, kind: str, name: str | None = None) -> int | None:
        if kind == "league":
            return 0
        if kind == "ground":
            return 1 + self.grounds.index(name) if name in self.grounds else None
        offset = 1 + len(self.grounds)
        if name not in self.teams:
            return None
        if kind == "strength":
            return offset + self.teams.index(name)
        return offset + len(self.teams) + self.teams.index(name)

    def _n_cols(self) -> int:
        return 1 + len(self.grounds) + 2 * len(self.teams)

    def _row(self, bat_first: str, chasing: str, ground: str) -> np.ndarray:
        """Feature row for 'bat_first beats chasing at ground'. Unknown names are left at zero."""
        x = np.zeros(self._n_cols())
        x[0] = 1.0
        for kind, name, value in (
            ("ground", ground, 1.0),
            ("strength", bat_first, 1.0),
            ("strength", chasing, -1.0),
            ("order", bat_first, 1.0),
            ("order", chasing, 1.0),
        ):
            col = self._col(kind, name)
            if col is not None:
                x[col] += value
        return x

    def _extra_variance(self, bat_first: str, chasing: str, ground: str) -> float:
        """Prior variance for names the model has never seen (a new team or ground)."""
        var = 0.0
        if ground not in self.grounds:
            var += self.scales["ground"] ** 2
        for team in (bat_first, chasing):
            if team not in self.teams:
                var += self.scales["strength"] ** 2 + self.scales["order"] ** 2
        return var

    def fit(self, matches: pd.DataFrame) -> "TossModel":
        """Fit on completed matches (columns t1 = batted first, t2, Ground, bat_first_won)."""
        self.teams = sorted(set(matches["t1"]) | set(matches["t2"]))
        self.grounds = sorted(matches["Ground"].unique())
        self.ground_counts = matches["Ground"].value_counts().to_dict()

        X = np.array([self._row(r.t1, r.t2, r.Ground) for r in matches.itertuples()])
        if len(X) == 0:
            X = np.zeros((0, self._n_cols()))
        y = matches["bat_first_won"].to_numpy(dtype=float)

        # Shrinkage: one penalty per column, 1 / prior variance.
        n_g, n_t = len(self.grounds), len(self.teams)
        tiny = 1e-6  # a scale of 0 switches that group of effects off
        penalty = np.concatenate([
            [1.0 / LEAGUE_SCALE ** 2],
            np.full(n_g, 1.0 / max(self.scales["ground"], tiny) ** 2),
            np.full(n_t, 1.0 / max(self.scales["strength"], tiny) ** 2),
            np.full(n_t, 1.0 / max(self.scales["order"], tiny) ** 2),
        ])

        # Newton's method. The penalty keeps the problem well behaved, so this
        # settles in a handful of steps.
        w = np.zeros(X.shape[1])
        for _ in range(100):
            p = _sigmoid(X @ w)
            grad = X.T @ (p - y) + penalty * w
            hess = X.T @ (X * (p * (1 - p))[:, None]) + np.diag(penalty)
            step = np.linalg.solve(hess, grad)
            w -= step
            if np.max(np.abs(step)) < 1e-9:
                break
        p = _sigmoid(X @ w)
        hess = X.T @ (X * (p * (1 - p))[:, None]) + np.diag(penalty)
        self.coef = w
        self.cov = np.linalg.inv(hess)  # how uncertain each effect still is
        return self

    # ── Predictions ──

    def prob_bat_first_wins(self, bat_first: str, chasing: str, ground: str) -> float:
        return float(_sigmoid(self._row(bat_first, chasing, ground) @ self.coef))

    def bat_first_advantage(self, ground: str, team: str | None = None,
                            opponent: str | None = None) -> tuple[float, float]:
        """Mean and standard deviation of the bat-first advantage, in log-odds.

        With no teams given this is the ground's effect for two average sides.
        With teams it also adds each side's liking for batting first or chasing.
        """
        x = np.zeros(self._n_cols())
        x[0] = 1.0
        var = 0.0
        col = self._col("ground", ground)
        if col is not None:
            x[col] = 1.0
        else:
            var += self.scales["ground"] ** 2
        for name in (team, opponent):
            if name is None:
                continue
            col = self._col("order", name)
            if col is not None:
                x[col] += 1.0
            else:
                var += self.scales["order"] ** 2
        mean = float(x @ self.coef)
        var += float(x @ self.cov @ x)
        return mean, math.sqrt(max(var, 0.0))

    def toss_call(self, ground: str, team: str | None = None,
                  opponent: str | None = None) -> TossCall:
        """Bat or field? With no teams, answers for two evenly matched average sides."""
        delta, sd = self.bat_first_advantage(ground, team, opponent)
        gap = 0.0
        for name, sign in ((team, 1.0), (opponent, -1.0)):
            col = self._col("strength", name) if name else None
            if col is not None:
                gap += sign * self.coef[col]
        win_if_bat = float(_sigmoid(gap + delta))
        win_if_field = float(_sigmoid(gap - delta))
        prob_bat_better = _normal_cdf(delta / sd) if sd > 0 else 0.5

        if prob_bat_better >= STRONG_CALL:
            label = "Bat first"
        elif prob_bat_better >= LEAN_CALL:
            label = "Lean bat first"
        elif prob_bat_better <= 1 - STRONG_CALL:
            label = "Field first"
        elif prob_bat_better <= 1 - LEAN_CALL:
            label = "Lean field first"
        else:
            label = "No clear edge"
        return TossCall(label, win_if_bat, win_if_field, prob_bat_better,
                        int(self.ground_counts.get(ground, 0)))

    def strength_table(self) -> pd.DataFrame:
        """Team ratings. Rating = win chance against an average side at a neutral ground."""
        rows = []
        for team in self.teams:
            s = self.coef[self._col("strength", team)]
            o = self.coef[self._col("order", team)]
            rows.append({
                "Team": team,
                "Rating": float(_sigmoid(s)),
                "Prefers": "Batting first" if o > 0.05 else ("Chasing" if o < -0.05 else "Either"),
                "strength": float(s),
                "order_pref": float(o),
            })
        return pd.DataFrame(rows).sort_values("strength", ascending=False).reset_index(drop=True)


def fit_model(matches: pd.DataFrame, scales: dict | None = None) -> TossModel:
    return TossModel(scales=dict(scales or DEFAULT_SCALES)).fit(matches)
