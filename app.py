import json
import math
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from model import fit_model, load_matches, load_schedules

CHASE_COLOR = "#2ecc71"
BAT_FIRST_COLOR = "#e74c3c"
NEUTRAL_COLOR = "#ffd866"
DEFAULT_TEAM = "IA EAGLES"

st.set_page_config(page_title="SCA Match Predictor", page_icon="🏏", layout="wide")


# ── Data and model ────────────────────────────────────────────────────────────

@st.cache_data
def get_matches():
    return load_matches()


@st.cache_data
def get_schedules():
    return load_schedules()


@st.cache_resource
def get_model():
    matches = load_matches()
    return fit_model(matches[matches["valid"]])


@st.cache_data
def get_evaluation():
    path = Path("docs/evaluation.json")
    return json.loads(path.read_text()) if path.exists() else None


df = get_matches()
valid = df[df["valid"]].copy()
model = get_model()  # always fitted on every completed match, whatever the filters say

all_teams = sorted(set(valid["t1"]) | set(valid["t2"]))
all_grounds = sorted(valid["Ground"].unique())
seasons = sorted(valid["Season"].unique(), reverse=True)


def call_colour(label):
    if "field" in label.lower():
        return CHASE_COLOR
    if "bat" in label.lower():
        return BAT_FIRST_COLOR
    return NEUTRAL_COLOR


def to_chance(log_odds):
    return 1 / (1 + math.exp(-log_odds))


# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("## 🏏 SCA Match Predictor")
    st.markdown("SCA Development League · " + " & ".join(sorted(seasons)))
    st.divider()

    default_index = all_teams.index(DEFAULT_TEAM) + 1 if DEFAULT_TEAM in all_teams else 0
    focus_team = st.selectbox("Focus team", ["All teams"] + all_teams, index=default_index)
    selected_ground = st.selectbox("Ground filter", ["All grounds"] + all_grounds)
    season_filter = st.selectbox("Season", ["Both"] + seasons)

    st.divider()
    st.markdown("### Head-to-head")
    h2h_team_a = st.selectbox(
        "Team A", all_teams,
        index=all_teams.index(DEFAULT_TEAM) if DEFAULT_TEAM in all_teams else 0,
    )
    h2h_team_b = st.selectbox("Team B", [t for t in all_teams if t != h2h_team_a], index=0)

    st.divider()
    st.caption(f"{len(valid)} completed matches · {len(seasons)} seasons · {len(all_grounds)} grounds")

# ── Apply filters ─────────────────────────────────────────────────────────────

season_matches = valid if season_filter == "Both" else valid[valid["Season"] == season_filter]
filtered = season_matches
if selected_ground != "All grounds":
    filtered = filtered[filtered["Ground"] == selected_ground]

if focus_team != "All teams":
    team_matches = filtered[(filtered["t1"] == focus_team) | (filtered["t2"] == focus_team)].copy()
    team_matches["team_batted_first"] = team_matches["t1"] == focus_team
    team_matches["team_won"] = team_matches["winner"] == focus_team
else:
    team_matches = filtered.copy()
    team_matches["team_batted_first"] = True
    team_matches["team_won"] = team_matches["bat_first_won"]

# ── Header ────────────────────────────────────────────────────────────────────

st.title("SCA Match Predictor")
st.markdown(
    f"**{focus_team}** · {selected_ground} · "
    f"{'both seasons' if season_filter == 'Both' else season_filter + ' season'} · "
    f"{len(team_matches)} matches"
)
st.divider()

# ── Toss recommendation ───────────────────────────────────────────────────────

st.subheader("Toss recommendation")

if selected_ground == "All grounds":
    st.info("Pick a ground in the sidebar to get a toss recommendation.")
else:
    team = focus_team if focus_team != "All teams" else None
    opponent = None
    if team:
        choice = st.selectbox("Opponent", ["Any opponent"] + [t for t in all_teams if t != team])
        opponent = choice if choice != "Any opponent" else None

    if opponent:
        call = model.toss_call(selected_ground, team, opponent)
        who = f"{team} vs {opponent} at {selected_ground}"
    else:
        call = model.toss_call(selected_ground)
        who = f"Two evenly matched sides at {selected_ground}"

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Call", call.label)
    c2.metric("Win chance batting first", f"{call.win_if_bat:.0%}")
    c3.metric("Win chance fielding first", f"{call.win_if_field:.0%}")
    c4.metric("Model confidence", f"{call.confidence:.0%}")

    line = (
        f"{who}: {call.win_if_bat:.0%} to win batting first, {call.win_if_field:.0%} fielding first. "
        f"The model is {call.confidence:.0%} sure which is better ({call.ground_matches} matches here)."
    )
    if call.label == "No clear edge":
        st.warning(f"**No clear edge.** {line} Go on pitch conditions.")
    elif "Lean" in call.label:
        st.warning(f"**{call.label}.** {line} Weak signal, so let pitch conditions overrule it.")
    else:
        st.success(f"**{call.label}.** {line}")

    raw = season_matches[season_matches["Ground"] == selected_ground]
    if len(raw):
        wins = int(raw["bat_first_won"].sum())
        st.caption(
            f"Raw record here: batting-first sides won {wins} of {len(raw)}. "
            "The model adjusts that for how strong the teams were and for the small sample."
        )

st.divider()

# ── Ground breakdown ──────────────────────────────────────────────────────────

st.subheader("All grounds")

rows = []
for ground in all_grounds:
    g = season_matches[season_matches["Ground"] == ground]
    call = model.toss_call(ground)
    mean, sd = model.bat_first_advantage(ground)
    rows.append({
        "Ground": ground,
        "Matches": len(g),
        "Bat first wins": int(g["bat_first_won"].sum()),
        "Chase wins": int((~g["bat_first_won"]).sum()),
        "Model: bat first wins": call.win_if_bat,
        "Confidence": call.confidence,
        "Recommendation": call.label,
        # 80% range, for the chart
        "low": to_chance(mean - 1.2816 * sd),
        "high": to_chance(mean + 1.2816 * sd),
    })
ground_stats = pd.DataFrame(rows).sort_values("Matches", ascending=False)

table = ground_stats.drop(columns=["low", "high"]).copy()
table["Model: bat first wins"] = table["Model: bat first wins"].map(lambda v: f"{v:.0%}")
table["Confidence"] = table["Confidence"].map(lambda v: f"{v:.0%}")
st.dataframe(
    table.style.map(
        lambda v: f"background-color:{call_colour(v)}33;color:{call_colour(v)}",
        subset=["Recommendation"],
    ),
    hide_index=True,
)
st.caption(
    "The wins columns are the raw record for the season filter. "
    "\"Model: bat first wins\" is the chance the side batting first wins when two evenly matched "
    "teams play there, using both seasons."
)

st.markdown("**Chance the side batting first wins, evenly matched teams**")
fig = go.Figure()
fig.add_trace(go.Scatter(
    x=ground_stats["Ground"],
    y=ground_stats["Model: bat first wins"] * 100,
    mode="markers",
    marker=dict(size=14, color=[call_colour(v) for v in ground_stats["Recommendation"]]),
    error_y=dict(
        type="data", symmetric=False,
        array=(ground_stats["high"] - ground_stats["Model: bat first wins"]) * 100,
        arrayminus=(ground_stats["Model: bat first wins"] - ground_stats["low"]) * 100,
        color="#8b93a1", thickness=1.5, width=6,
    ),
    hovertemplate="%{x}<br>%{y:.0f}% batting first<extra></extra>",
))
fig.add_hline(y=50, line_dash="dot", line_color="#8b93a1", annotation_text="no edge")
fig.update_layout(
    template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    yaxis=dict(title="Win %", range=[0, 100]), xaxis_title="", showlegend=False,
    margin=dict(t=10, b=0),
)
st.plotly_chart(fig)
st.caption("Dot = best estimate. Bar = 80% range. A bar that crosses the dotted line means the edge is not certain.")

st.divider()

# ── Upcoming fixtures ─────────────────────────────────────────────────────────

fixture_team = focus_team if focus_team != "All teams" else None
st.subheader("Upcoming fixtures" + (f" — {fixture_team}" if fixture_team else ""))

upcoming = get_schedules()
upcoming = upcoming[upcoming["DATE"] == "TBD"]
if season_filter != "Both":
    upcoming = upcoming[upcoming["Season"] == season_filter]
if fixture_team:
    upcoming = upcoming[(upcoming["t1"] == fixture_team) | (upcoming["t2"] == fixture_team)]
upcoming = upcoming.sort_values("#")

if upcoming.empty:
    st.info("No unplayed fixtures for the current filters.")
else:
    for row in upcoming.itertuples():
        team = fixture_team or row.t1
        opponent = row.t2 if row.t1 == team else row.t1
        call = model.toss_call(row.Ground, team, opponent)
        with st.container(border=True):
            st.markdown(f"**{team} vs {opponent}** — {row.Ground} · {row.Season} season · {row.Time}")
            st.write(
                f"**{call.label}** for {team}: {call.win_if_bat:.0%} batting first, "
                f"{call.win_if_field:.0%} fielding first · {call.confidence:.0%} sure"
            )

st.divider()

# ── Team ratings ──────────────────────────────────────────────────────────────

st.subheader("Team ratings")
ratings = model.strength_table()
played = pd.concat([valid["t1"], valid["t2"]]).value_counts()
won = valid["winner"].value_counts()
ratings["Played"] = ratings["Team"].map(played).fillna(0).astype(int)
ratings["Won"] = ratings["Team"].map(won).fillna(0).astype(int)
ratings["Rating"] = ratings["Rating"].map(lambda v: f"{v:.0%}")
st.dataframe(ratings[["Team", "Played", "Won", "Rating"]], hide_index=True)
st.caption("Rating = chance of beating an average side in this league, after allowing for who each team played.")

st.divider()

# ── Team stats ────────────────────────────────────────────────────────────────

if focus_team != "All teams":
    st.subheader(f"{focus_team} — batting first vs chasing")

    bf = team_matches[team_matches["team_batted_first"]]
    ch = team_matches[~team_matches["team_batted_first"]]

    for col, label, part in zip(st.columns(2), ("When batting first", "When chasing"), (bf, ch)):
        with col:
            st.markdown(f"**{label}**")
            if len(part):
                w = int(part["team_won"].sum())
                st.metric("Record", f"{w}W – {len(part) - w}L", f"{w / len(part):.0%} win rate")
            else:
                st.write("No data for current filters")
    st.caption(
        "Raw record only. In testing, a team's own bat-or-chase split did not help predict results, "
        "so the model does not use it."
    )

    st.divider()
    st.subheader(f"{focus_team} match history")

    display = team_matches.sort_values("DATE_dt", ascending=False).copy()
    display["Date"] = display["DATE_dt"].dt.strftime("%d %b %Y")
    display["Opponent"] = display.apply(lambda r: r["t2"] if r["team_batted_first"] else r["t1"], axis=1)
    display["Batted first?"] = display["team_batted_first"].map({True: "Yes", False: "No"})
    display["Result"] = display["team_won"].map({True: "Won", False: "Lost"})

    st.dataframe(
        display[["Date", "Season", "Opponent", "Ground", "Batted first?", "Result", "RESULT"]],
        hide_index=True,
    )

else:
    st.subheader("All results")
    display = filtered.sort_values("DATE_dt", ascending=False).copy()
    display["Date"] = display["DATE_dt"].dt.strftime("%d %b %Y")
    display["Batting first won?"] = display["bat_first_won"].map({True: "Yes", False: "No"})
    st.dataframe(
        display[["Date", "Season", "t1", "t2", "Ground", "Batting first won?", "RESULT"]].rename(
            columns={"t1": "Batted first", "t2": "Chased"}
        ),
        hide_index=True,
    )

st.divider()

# ── Head-to-head ──────────────────────────────────────────────────────────────

st.subheader(f"Head-to-head: {h2h_team_a} vs {h2h_team_b}")

h2h = filtered[
    ((filtered["t1"] == h2h_team_a) & (filtered["t2"] == h2h_team_b)) |
    ((filtered["t1"] == h2h_team_b) & (filtered["t2"] == h2h_team_a))
].copy()

if h2h.empty:
    st.info(f"No completed matches between {h2h_team_a} and {h2h_team_b} for the current filters.")
else:
    a_wins = int((h2h["winner"] == h2h_team_a).sum())
    b_wins = int((h2h["winner"] == h2h_team_b).sum())

    c1, c2, c3 = st.columns(3)
    c1.metric(f"{h2h_team_a} wins", a_wins)
    c2.metric(f"{h2h_team_b} wins", b_wins)
    c3.metric("Matches played", len(h2h))

    for col, team in zip(st.columns(2), (h2h_team_a, h2h_team_b)):
        batted = h2h[h2h["t1"] == team]
        with col:
            st.markdown(f"**When {team} batted first**")
            if len(batted):
                w = int((batted["winner"] == team).sum())
                st.metric("Record", f"{w}W – {len(batted) - w}L", f"{w / len(batted):.0%} win rate")
            else:
                st.write("No matches for current filters")

    display_h2h = h2h.sort_values("DATE_dt", ascending=False).copy()
    display_h2h["Date"] = display_h2h["DATE_dt"].dt.strftime("%d %b %Y")
    st.dataframe(
        display_h2h[["Date", "Season", "t1", "t2", "Ground", "RESULT"]].rename(
            columns={"t1": "Batted first", "t2": "Chased"}
        ),
        hide_index=True,
    )

st.divider()

# ── How the model was checked ─────────────────────────────────────────────────

with st.expander("How the model works and how well it does"):
    st.markdown(
        "The model estimates three things together: how strong each team is, how much batting first "
        "helps across the league, and how much each ground shifts that. Small samples are pulled "
        "towards the league average, so five matches at a ground cannot produce a confident call.\n\n"
        "It was tested on matches it had not seen. Lower error is better; 0.250 is a coin flip."
    )
    evaluation = get_evaluation()
    if evaluation:
        loo, fwd = evaluation["leave_one_out"], evaluation["forward_2025"]
        st.dataframe(
            pd.DataFrame({
                "Method": list(loo),
                f"Error, all {evaluation['matches']} matches": [f"{loo[m]['brier']:.3f}" for m in loo],
                "Error, 2025 season predicted from earlier matches": [f"{fwd[m]['brier']:.3f}" for m in loo],
            }),
            hide_index=True,
        )
    st.caption(
        "The data records who batted first, not who won the toss, so this measures the effect of "
        "batting order. Pitch and weather on the day are not in the data."
    )
