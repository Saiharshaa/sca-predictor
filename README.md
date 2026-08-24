# SCA Match Predictor

A toss-strategy analyser for the SCA Development League, built on match result and
schedule data from the Singapore Cricket Association website. It's not a predictive
model — there's no toss data recorded anywhere — it's a historical win-rate breakdown
that turns "bat or field?" into a data-backed call instead of a guess.

![App screenshot](docs/screenshot.jpg)

## What it does

- Recommends bat-first or field-first for any ground, based on historical win rates
  (with a "sample too small" warning below 3 completed matches)
- Breaks down bat-first % vs chase % for every ground, as a table and a chart
- Surfaces IA Eagles' unplayed fixtures (from the schedule's `TBD` rows) with a toss
  recommendation for each one's ground
- Lets you pick any two teams and see their head-to-head record, split by who batted first
- Filters everything above by season — Both, 2025, or 2024

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

Then open http://localhost:8501 in your browser.

## Data

- `data/results.csv` + `data/schedule.csv` — 2025 season (35 matches)
- `data/results_2024.csv` + `data/schedule_2024.csv` — 2024 season (56 matches)

Both seasons exported directly from the Singapore Cricket Association website. Team ONE
in `results.csv` always batted first; the winner is parsed from the `RESULT` string.

## Key finding

Across 77 completed matches over both seasons, chasing wins more often than batting
first at 5 of 6 grounds — CSC is the lone exception, where bat-first teams win 88% of
the time.

| Ground | Matches | Bat first % | Chase % | Recommendation |
|---|---|---|---|---|
| SNCG | 33 | 39% | 61% | Field first |
| SCC Padang | 14 | 36% | 64% | Field first |
| IA | 9 | 33% | 67% | Field first |
| CSC | 8 | 88% | 12% | Bat first |
| SNCG Singa Oval | 8 | 38% | 62% | Field first |
| Dempsey | 5 | 20% | 80% | Field first |

IA Eagles specifically win 50% of games when chasing vs 17% when batting first.
