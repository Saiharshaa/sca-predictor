"""Honest test of the toss model against the old raw-win-rate method.

Run:  python evaluate.py

Every number here is "out of sample": each match is predicted by a model that
never saw that match. Two tests:

1. Leave one out  - hide one match, fit on the other 76, predict it. Repeat for all 77.
2. Forward        - predict each 2025-season match using only matches played before
                    that day, with the shrinkage settings picked from 2024 alone.
                    This is how the app is really used.

The thing being predicted is "did the side batting first win?". Scores:
  Brier     - average squared error of the probability. Lower is better. 0.25 = coin flip.
  Log loss  - punishes confident wrong calls harder. Lower is better. 0.693 = coin flip.
  Accuracy  - share of matches where the favoured side won.
"""

from __future__ import annotations

import itertools
import json
import sys

import numpy as np
import pandas as pd

from model import fit_model, load_matches

GRID = {
    "strength": [0.5, 1.0, 1.5, 2.0, 3.0],
    "ground": [0.0, 0.25, 0.5, 1.0],
    "order": [0.0, 0.25, 0.5, 1.0],
}
CLIP = 0.02  # the old method can say 0% or 100%; clip so log loss stays finite


# ── Predictors: each takes training matches and returns a function row -> probability ──

def coin_flip(train, **_):
    return lambda row: 0.5


def league_rate(train, **_):
    rate = train["bat_first_won"].mean() if len(train) else 0.5
    return lambda row: rate


def old_ground_rate(train, **_):
    """The old app: raw bat-first win rate at the ground (50% if the ground is unseen)."""
    rates = train.groupby("Ground")["bat_first_won"].mean().to_dict()
    return lambda row: rates.get(row.Ground, 0.5)


def model_predictor(scales):
    def build(train, **_):
        if len(train) == 0:
            return lambda row: 0.5
        model = fit_model(train, scales)
        return lambda row: model.prob_bat_first_wins(row.t1, row.t2, row.Ground)
    return build


# ── Test protocols ──

def leave_one_out(matches, build):
    probs = []
    for i in range(len(matches)):
        predict = build(matches.drop(matches.index[i]))
        probs.append(predict(matches.iloc[i]))
    return np.array(probs)


def forward(matches, test_mask, build):
    """Predict each test match from matches on strictly earlier dates."""
    probs = []
    for row in matches[test_mask].itertuples():
        predict = build(matches[matches["DATE_dt"] < row.DATE_dt])
        probs.append(predict(row))
    return np.array(probs)


def score(probs, won):
    won = won.astype(float)
    clipped = np.clip(probs, CLIP, 1 - CLIP)
    decided = probs != 0.5
    return {
        "brier": float(np.mean((probs - won) ** 2)),
        "log_loss": float(-np.mean(won * np.log(clipped) + (1 - won) * np.log(1 - clipped))),
        "accuracy": float(np.mean((probs[decided] > 0.5) == (won[decided] == 1))) if decided.any() else float("nan"),
        "n": int(len(probs)),
    }


def pick_scales(matches):
    """Grid search by leave-one-out log loss."""
    won = matches["bat_first_won"].to_numpy()
    best, best_loss, table = None, np.inf, []
    for s, g, o in itertools.product(GRID["strength"], GRID["ground"], GRID["order"]):
        scales = {"strength": s, "ground": g, "order": o}
        loss = score(leave_one_out(matches, model_predictor(scales)), won)["log_loss"]
        table.append((loss, scales))
        if loss < best_loss:
            best, best_loss = scales, loss
    return best, sorted(table, key=lambda t: t[0])


def main():
    matches = load_matches()
    matches = matches[matches["valid"]].sort_values("DATE_dt").reset_index(drop=True)
    won = matches["bat_first_won"].to_numpy()
    print(f"{len(matches)} completed matches, bat-first side won {won.mean():.0%}\n")

    print("Picking shrinkage settings by leave-one-out on all matches ...")
    best_all, table = pick_scales(matches)
    print(f"  best: {best_all}")
    print("  top 5 settings (log loss):")
    for loss, scales in table[:5]:
        print(f"    {loss:.4f}  {scales}")

    methods = {
        "Coin flip": coin_flip,
        "League-wide rate": league_rate,
        "Old app: raw ground win rate": old_ground_rate,
        "Team strength only": model_predictor({**best_all, "ground": 0.0, "order": 0.0}),
        "Strength + ground": model_predictor({**best_all, "order": 0.0}),
        "Full model": model_predictor(best_all),
    }

    report = {"matches": int(len(matches)), "scales": best_all, "leave_one_out": {}, "forward_2025": {}}

    print("\n1. Leave one out, all matches")
    print(f"  {'method':32s} {'Brier':>7s} {'LogLoss':>8s} {'Accuracy':>9s}")
    for name, build in methods.items():
        s = score(leave_one_out(matches, build), won)
        report["leave_one_out"][name] = s
        print(f"  {name:32s} {s['brier']:7.3f} {s['log_loss']:8.3f} {s['accuracy']:9.0%}")

    # Forward test: settings picked from the 2024 season only, so 2025 is untouched.
    is_2025 = (matches["Season"] == "2025").to_numpy()
    best_2024, _ = pick_scales(matches[~is_2025].reset_index(drop=True))
    print(f"\n2. Forward test on the 2025 season ({is_2025.sum()} matches)")
    print(f"  settings picked from 2024 only: {best_2024}")
    forward_methods = {
        "Coin flip": coin_flip,
        "League-wide rate": league_rate,
        "Old app: raw ground win rate": old_ground_rate,
        "Team strength only": model_predictor({**best_2024, "ground": 0.0, "order": 0.0}),
        "Strength + ground": model_predictor({**best_2024, "order": 0.0}),
        "Full model": model_predictor(best_2024),
    }
    print(f"  {'method':32s} {'Brier':>7s} {'LogLoss':>8s} {'Accuracy':>9s}")
    for name, build in forward_methods.items():
        s = score(forward(matches, is_2025, build), won[is_2025])
        report["forward_2025"][name] = s
        print(f"  {name:32s} {s['brier']:7.3f} {s['log_loss']:8.3f} {s['accuracy']:9.0%}")
    report["forward_2025_scales"] = best_2024

    if "--json" in sys.argv:
        with open("docs/evaluation.json", "w") as fh:
            json.dump(report, fh, indent=2)
        print("\nwrote docs/evaluation.json")


if __name__ == "__main__":
    main()
