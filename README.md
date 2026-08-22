# SCA Match Predictor

Toss strategy tool for SCA Development League 2025, built on match result and schedule data from the Singapore Cricket Association website.

## What it does

- Shows whether teams win more often batting first or chasing, broken down by ground
- Gives a toss recommendation for each ground (IA, SCC Padang, SNCG, CSC, SNCG Singa Oval)
- Filters by team so you can see IA Eagles' specific record at each venue

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

Then open http://localhost:8501 in your browser.

## Data

- `data/results.csv` — 35 completed matches from SCA Development League 2025
- `data/schedule.csv` — full fixture list with ground assignments

Both exported directly from the Singapore Cricket Association website.

## Key finding

Across all 5 grounds, chasing teams win more often than batting-first teams. The effect is strongest at SNCG Singa Oval (75% chase win rate) and SCC Padang (69%). IA Eagles specifically win 3 out of 4 games when chasing vs 1 out of 3 when batting first.
