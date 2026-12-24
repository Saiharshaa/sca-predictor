# SCA Match Predictor

A toss-strategy model for the SCA Development League, built on match result and
schedule data from the Singapore Cricket Association website. It answers "bat or
field?" for a ground and a fixture, says how sure it is, and has been tested on
matches it had not seen.

![App screenshot](docs/screenshot.jpg)

## What it does

- Recommends bat first or field first for any ground, or for a specific fixture
  (your team against a named opponent), with each side's win chance either way
- Gives a confidence figure, and only "leans" or says "no clear edge" when the data is thin
- Shows every ground with its raw record next to the model's estimate and an 80% range
- Lists the focus team's unplayed fixtures (the schedule's `TBD` rows) with a call for each
- Rates every team after allowing for who they played
- Head-to-head records for any two teams, and a season filter

## How the model works

The first version compared raw win rates per ground with a 60% cut-off. That mixes up
two things: how good the teams were, and whether batting first helps at that ground.
All 8 matches at CSC involve the home side, so "bat first wins 88% at CSC" was mostly a
statement about who was batting.

The model (`model.py`) estimates three things together with a regularised logistic
regression (a Bradley-Terry model with a batting-order term):

    log-odds that the side batting first wins =
        league-wide bat-first effect + ground effect + strength(bat first) - strength(chasing)

Each effect is pulled towards zero (shrinkage), so 5 matches at a ground cannot produce
a confident call. The uncertainty left in each estimate gives the confidence figure:
the model calls "Bat first" or "Field first" at 75% or more, "Lean" at 60 to 75%, and
"No clear edge" below that.

## How well it does

`python evaluate.py` scores each method only on matches it had not seen. The target is
"did the side batting first win?". Brier score is the average squared error of the
predicted probability: lower is better, and 0.250 is a coin flip.

| Method | Leave one out, 77 matches | 2025 season, predicted from earlier matches (31) |
|---|---|---|
| Coin flip | 0.250 | 0.250 |
| League-wide bat-first rate | 0.249 | 0.242 |
| Old app: raw ground win rate | 0.253 (66% right) | 0.278 (57% right) |
| Team strength only | 0.200 (65%) | 0.207 (68%) |
| **This model: strength + ground** | **0.193 (69%)** | **0.205 (68%)** |

What that says, plainly:

- The old raw-win-rate method was no better than a coin flip on unseen matches.
- Most of the gain comes from knowing team strength. The ground effect adds a little on top.
- The 2025 column is the cleaner test: the shrinkage settings were picked from 2024 alone.
  The leave-one-out column picked them on the same 77 matches, so it flatters slightly.
- 31 test matches is a small sample. The direction is clear; the exact numbers are not.
- A per-team "prefers batting first / chasing" effect was tested and did not help, so it is
  switched off. IA Eagles' 1 from 6 batting first is not enough to act on.

## What it recommends

For two evenly matched sides, using all 77 completed matches:

| Ground | Matches | Raw bat-first wins | Model: bat first wins | Confidence | Call |
|---|---|---|---|---|---|
| SNCG | 33 | 13 | 39% | 90% | Field first |
| SCC Padang | 14 | 5 | 39% | 83% | Field first |
| IA | 9 | 3 | 38% | 84% | Field first |
| CSC | 8 | 7 | 56% | 68% | Lean bat first |
| SNCG Singa Oval | 8 | 3 | 41% | 77% | Field first |
| Dempsey | 5 | 1 | 41% | 73% | Lean field first |

Chasing is the better call across the league. CSC is the one ground that leans the other
way, and only weakly once the home side's strength is taken out; that call is the most
sensitive to the shrinkage setting.

## Limits

- The data records who batted first, not who won the toss or what they chose. The model
  measures the effect of batting order, after adjusting for team strength.
- Pitch, weather and team selection on the day are not in the data.
- 77 matches over two seasons is a small sample, which is why every call carries a
  confidence figure.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

Then open http://localhost:8501 in your browser.

```bash
python evaluate.py        # re-run the out-of-sample comparison (about a minute)
python -m pytest          # model tests (needs pytest)
```

## Data

- `data/results.csv` + `data/schedule.csv`: 2025 season
- `data/results_2024.csv` + `data/schedule_2024.csv`: 2024 season

Both seasons were exported from the Singapore Cricket Association website. Team ONE in
the results files always batted first; the winner is parsed from the `RESULT` string.
Abandoned and forfeited matches are left out. Adding a season means adding its two files
to `SEASON_FILES` in `model.py` and re-running `evaluate.py --json`.
