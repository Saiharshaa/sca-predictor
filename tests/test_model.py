"""Checks for the toss model. Run with:  python -m pytest"""

import numpy as np
import pandas as pd
import pytest

from model import _winner, fit_model, load_matches


@pytest.fixture(scope="module")
def matches():
    df = load_matches()
    return df[df["valid"]]


def test_data_loads_with_a_ground_for_every_completed_match(matches):
    assert len(matches) == 77
    assert matches["Ground"].notna().all()
    assert matches["DATE_dt"].notna().all()


def test_winner_parsing():
    row = {"t1": "MARINA CC 1", "t2": "MARINA CC 11"}
    assert _winner({**row, "RESULT": "MARINA CC 11 won by 3 Runs"}) == "MARINA CC 11"
    assert _winner({**row, "RESULT": "MARINA CC 1 won by 3 Runs (D/L)"}) == "MARINA CC 1"
    assert _winner({**row, "RESULT": "Abandoned."}) is None
    assert _winner({**row, "RESULT": "Forfeited. Winner: MARINA CC 1"}) is None


def test_probabilities_are_consistent(matches):
    model = fit_model(matches)
    for ground in model.grounds:
        call = model.toss_call(ground, "IA EAGLES", "SCC LIONS")
        other = model.toss_call(ground, "SCC LIONS", "IA EAGLES")
        # If Eagles bat first, Lions field first: the two chances must add to 1.
        assert call.win_if_bat + other.win_if_field == pytest.approx(1.0)
        assert 0 < call.win_if_bat < 1 and 0 < call.prob_bat_better < 1
        assert call.win_if_bat == pytest.approx(model.prob_bat_first_wins("IA EAGLES", "SCC LIONS", ground))


def test_best_team_rates_highest(matches):
    ratings = fit_model(matches).strength_table()
    assert ratings.iloc[0]["Team"] == "SCC LIONS"  # 22 wins from 24


def test_unknown_ground_and_team_do_not_crash_and_stay_cautious(matches):
    model = fit_model(matches)
    call = model.toss_call("BRAND NEW GROUND", "NEW TEAM", "IA EAGLES")
    assert call.ground_matches == 0
    known = model.toss_call("SNCG")
    assert call.confidence < known.confidence


def test_small_samples_are_shrunk(matches):
    """Dempsey has 5 matches and a raw 20% bat-first rate; the model must not go that far."""
    model = fit_model(matches)
    dempsey = model.toss_call("Dempsey")
    assert 0.30 < dempsey.win_if_bat < 0.50


def test_model_recovers_a_planted_ground_effect():
    """Simulate a league where batting first is good at ground A and bad at ground B."""
    rng = np.random.default_rng(0)
    teams = [f"T{i}" for i in range(8)]
    strength = dict(zip(teams, rng.normal(0, 1, len(teams))))
    rows = []
    for _ in range(1500):
        a, b = rng.choice(teams, 2, replace=False)
        ground = rng.choice(["A", "B"])
        logit = strength[a] - strength[b] + (0.8 if ground == "A" else -0.8)
        rows.append({"t1": a, "t2": b, "Ground": ground,
                     "bat_first_won": rng.random() < 1 / (1 + np.exp(-logit))})
    model = fit_model(pd.DataFrame(rows), {"strength": 1.0, "ground": 1.0, "order": 0.0})
    assert model.toss_call("A").label == "Bat first"
    assert model.toss_call("B").label == "Field first"
    assert model.bat_first_advantage("A")[0] == pytest.approx(0.8, abs=0.25)
    best = max(strength, key=strength.get)
    assert model.strength_table().iloc[0]["Team"] == best
