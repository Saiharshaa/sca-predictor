import streamlit as st
import pandas as pd
import plotly.express as px
import re

CHASE_COLOR = "#2ecc71"
BAT_FIRST_COLOR = "#e74c3c"

st.set_page_config(page_title="SCA Match Predictor", page_icon="🏏", layout="wide")


def norm(s):
    return str(s).strip().upper()


# ── Data loading ──────────────────────────────────────────────────────────────

@st.cache_data
def load_data():
    def merge_season(results_path, schedule_path, season_label):
        results = pd.read_csv(results_path)
        schedule = pd.read_csv(schedule_path)
        results["t1"] = results["Team ONE"].apply(norm)
        results["t2"] = results["TEAM TWO"].apply(norm)
        schedule["t1"] = schedule["Team One"].apply(norm)
        schedule["t2"] = schedule["Team Two"].apply(norm)
        schedule["DATE"] = schedule["Date"].apply(norm)
        results["DATE"] = results["DATE"].apply(norm)
        merged = results.merge(
            schedule[["t1", "t2", "DATE", "Ground"]], on=["t1", "t2", "DATE"], how="left"
        )
        also = results.merge(
            schedule[["t1", "t2", "DATE", "Ground"]].rename(columns={"t1": "t2", "t2": "t1"}),
            on=["t1", "t2", "DATE"], how="left",
        )
        merged["Ground"] = merged["Ground"].fillna(also["Ground"])
        merged["Season"] = season_label
        return merged

    df25 = merge_season("data/results.csv", "data/schedule.csv", "2025")
    df24 = merge_season("data/results_2024.csv", "data/schedule_2024.csv", "2024")
    combined = pd.concat([df25, df24], ignore_index=True)

    def get_winner(row):
        result = str(row["RESULT"])
        if "Abandoned" in result or "Forfeited" in result:
            return None
        for t in [row["t1"], row["t2"]]:
            if result.upper().startswith(t):
                return t
        return None

    combined["winner"] = combined.apply(get_winner, axis=1)
    combined["valid"] = combined["winner"].notna()
    combined["bat_first_won"] = combined["winner"] == combined["t1"]
    combined["DATE_dt"] = pd.to_datetime(combined["DATE"], format="%m/%d/%Y", errors="coerce")
    return combined


@st.cache_data
def load_schedules():
    def prep(schedule_path, season_label):
        schedule = pd.read_csv(schedule_path)
        schedule["t1"] = schedule["Team One"].apply(norm)
        schedule["t2"] = schedule["Team Two"].apply(norm)
        schedule["DATE"] = schedule["Date"].apply(norm)
        schedule["Season"] = season_label
        return schedule

    s25 = prep("data/schedule.csv", "2025")
    s24 = prep("data/schedule_2024.csv", "2024")
    return pd.concat([s25, s24], ignore_index=True)


df = load_data()
valid = df[df["valid"]].copy()

all_teams = sorted(
    set(valid["t1"].unique()) | set(valid["t2"].unique())
)
all_grounds = sorted(valid["Ground"].dropna().unique())

# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("## 🏏 SCA Match Predictor")
    st.markdown("SCA Development League · 2024 & 2025")
    st.divider()

    focus_team = st.selectbox("Focus team", ["All teams"] + all_teams, index=all_teams.index("IA EAGLES") + 1)
    selected_ground = st.selectbox("Ground filter", ["All grounds"] + all_grounds)
    season_filter = st.selectbox("Season", ["Both", "2025", "2024"])

    st.divider()
    st.markdown("### Head-to-head")
    h2h_team_a = st.selectbox("Team A", all_teams, index=all_teams.index("IA EAGLES"))
    h2h_team_b = st.selectbox(
        "Team B", [t for t in all_teams if t != h2h_team_a],
        index=0,
    )

    st.divider()
    st.caption(f"77 completed matches · 2 seasons · {len(all_grounds)} grounds")

# ── Apply filters ─────────────────────────────────────────────────────────────

filtered = valid.copy()
if season_filter != "Both":
    filtered = filtered[filtered["Season"] == season_filter]
if selected_ground != "All grounds":
    filtered = filtered[filtered["Ground"] == selected_ground]

if focus_team != "All teams":
    team_matches = filtered[
        filtered["t1"].str.contains(focus_team, regex=False) |
        filtered["t2"].str.contains(focus_team, regex=False)
    ].copy()
    team_matches["team_batted_first"] = team_matches["t1"].str.contains(focus_team, regex=False)
    team_matches["team_won"] = team_matches["winner"].str.contains(focus_team, regex=False)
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
    st.info("Select a specific ground in the sidebar to get a toss recommendation.")
else:
    g_data = filtered  # already filtered to ground
    total = len(g_data)
    bf_wins = int(g_data["bat_first_won"].sum())
    ch_wins = total - bf_wins
    chase_pct = ch_wins / total * 100 if total > 0 else 0
    bat_pct = bf_wins / total * 100 if total > 0 else 0

    c1, c2, c3 = st.columns(3)
    c1.metric("Matches at this ground", total)
    c2.metric("Bat first win %", f"{bat_pct:.0f}%", f"{bf_wins} wins")
    c3.metric("Chase win %", f"{chase_pct:.0f}%", f"{ch_wins} wins")

    if total < 3:
        st.warning(f"Only {total} completed matches at {selected_ground} — too small a sample to act on.")
    elif chase_pct >= 60:
        st.success(
            f"✅ **Elect to field at {selected_ground}.** "
            f"Chasing teams win {chase_pct:.0f}% of matches here ({ch_wins}/{total}). "
            f"Bowl first, set a chase."
        )
    elif bat_pct >= 60:
        st.error(
            f"🏏 **Elect to bat at {selected_ground}.** "
            f"Batting-first teams win {bat_pct:.0f}% here ({bf_wins}/{total}). "
            f"Post a total and defend."
        )
    else:
        st.warning(
            f"⚖️ **Genuinely 50/50 at {selected_ground}.** "
            f"Bat first: {bat_pct:.0f}%, Chase: {chase_pct:.0f}%. Go on pitch conditions."
        )

st.divider()

# ── Ground breakdown table ────────────────────────────────────────────────────

st.subheader("All grounds")

source = valid if season_filter == "Both" else valid[valid["Season"] == season_filter]
ground_stats = (
    source.groupby("Ground")
    .apply(lambda g: pd.Series({
        "Matches": len(g),
        "Bat first wins": int(g["bat_first_won"].sum()),
        "Chase wins": int((~g["bat_first_won"]).sum()),
        "Bat first %": g["bat_first_won"].mean() * 100,
        "Chase %": (1 - g["bat_first_won"].mean()) * 100,
        "Recommendation": (
            "Field first" if (1 - g["bat_first_won"].mean()) >= 0.60
            else ("Bat first" if g["bat_first_won"].mean() >= 0.60 else "50 / 50")
        ),
    }))
    .reset_index()
    .sort_values("Matches", ascending=False)
)

def colour_rec(val):
    if val == "Field first":
        return f"background-color:{CHASE_COLOR}33;color:{CHASE_COLOR}"
    if val == "Bat first":
        return f"background-color:{BAT_FIRST_COLOR}33;color:{BAT_FIRST_COLOR}"
    return "background-color:#fff3cd33;color:#ffd866"

display_ground_stats = ground_stats.copy()
display_ground_stats["Bat first %"] = display_ground_stats["Bat first %"].map(lambda v: f"{v:.0f}%")
display_ground_stats["Chase %"] = display_ground_stats["Chase %"].map(lambda v: f"{v:.0f}%")

st.dataframe(
    display_ground_stats.style.map(colour_rec, subset=["Recommendation"]),
    use_container_width=True,
    hide_index=True,
)

st.markdown("**Chase % vs bat-first % by ground**")
chart_data = ground_stats.melt(
    id_vars="Ground", value_vars=["Bat first %", "Chase %"],
    var_name="Outcome", value_name="Win %",
)
fig = px.bar(
    chart_data, x="Ground", y="Win %", color="Outcome", barmode="group",
    color_discrete_map={"Bat first %": BAT_FIRST_COLOR, "Chase %": CHASE_COLOR},
    template="plotly_dark",
)
fig.update_layout(
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    legend_title_text="", margin=dict(t=10, b=0),
)
st.plotly_chart(fig, use_container_width=True)

st.divider()

# ── Upcoming fixtures ─────────────────────────────────────────────────────────

st.subheader("Upcoming fixtures — IA Eagles")

def ground_recommendation(ground):
    row = ground_stats[ground_stats["Ground"] == ground]
    if row.empty:
        return None
    r = row.iloc[0]
    return r["Recommendation"], r["Bat first %"], r["Chase %"], int(r["Matches"])

schedules = load_schedules()
upcoming = schedules[schedules["DATE"] == "TBD"].copy()
if season_filter != "Both":
    upcoming = upcoming[upcoming["Season"] == season_filter]
ia_upcoming = upcoming[
    (upcoming["t1"] == "IA EAGLES") | (upcoming["t2"] == "IA EAGLES")
].sort_values("#")

if ia_upcoming.empty:
    st.info("No unplayed IA Eagles fixtures for the current season filter.")
else:
    for _, row in ia_upcoming.iterrows():
        opponent = row["t2"] if row["t1"] == "IA EAGLES" else row["t1"]
        ground = row["Ground"]
        with st.container(border=True):
            st.markdown(f"**IA Eagles vs {opponent}** — {ground} · {row['Season']} season · {row['Time']}")
            rec = ground_recommendation(ground)
            if rec is None:
                st.caption("No historical data for this ground yet.")
            else:
                recommendation, bat_pct, chase_pct, matches = rec
                if matches < 3:
                    st.warning(f"Only {matches} completed match(es) at {ground} — too small a sample to act on.")
                else:
                    icon = {"Field first": "✅", "Bat first": "🏏"}.get(recommendation, "⚖️")
                    st.write(
                        f"{icon} **{recommendation}** — Bat first {bat_pct:.0f}% · "
                        f"Chase {chase_pct:.0f}% ({matches} matches at {ground})"
                    )

st.divider()

# ── Team stats ────────────────────────────────────────────────────────────────

if focus_team != "All teams":
    st.subheader(f"{focus_team} — batting first vs chasing")

    bf = team_matches[team_matches["team_batted_first"]]
    ch = team_matches[~team_matches["team_batted_first"]]

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**When batting first**")
        if len(bf):
            w = int(bf["team_won"].sum())
            l = len(bf) - w
            pct = w / len(bf) * 100
            st.metric("Record", f"{w}W – {l}L", f"{pct:.0f}% win rate")
        else:
            st.write("No data for current filters")
    with c2:
        st.markdown("**When chasing**")
        if len(ch):
            w = int(ch["team_won"].sum())
            l = len(ch) - w
            pct = w / len(ch) * 100
            st.metric("Record", f"{w}W – {l}L", f"{pct:.0f}% win rate")
        else:
            st.write("No data for current filters")

    st.divider()
    st.subheader(f"{focus_team} match history")

    display = team_matches.sort_values("DATE_dt", ascending=False).copy()
    display["Date"] = display["DATE_dt"].dt.strftime("%d %b %Y")
    display["Opponent"] = display.apply(
        lambda r: r["t2"] if r["team_batted_first"] else r["t1"], axis=1
    )
    display["Batted first?"] = display["team_batted_first"].map({True: "Yes", False: "No"})
    display["Result"] = display["team_won"].map({True: "✅ W", False: "❌ L"})

    st.dataframe(
        display[["Date", "Season", "Opponent", "Ground", "Batted first?", "Result", "RESULT"]],
        use_container_width=True,
        hide_index=True,
    )

else:
    st.subheader("All results")
    display = filtered.sort_values("DATE_dt", ascending=False).copy()
    display["Date"] = display["DATE_dt"].dt.strftime("%d %b %Y")
    display["Batting first won?"] = display["bat_first_won"].map({True: "✅ Yes", False: "❌ No"})
    st.dataframe(
        display[["Date", "Season", "t1", "t2", "Ground", "Batting first won?", "RESULT"]].rename(
            columns={"t1": "Batted first", "t2": "Chased"}
        ),
        use_container_width=True,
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

    a_bat = h2h[h2h["t1"] == h2h_team_a]
    b_bat = h2h[h2h["t1"] == h2h_team_b]

    c1, c2 = st.columns(2)
    with c1:
        st.markdown(f"**When {h2h_team_a} batted first**")
        if len(a_bat):
            w = int((a_bat["winner"] == h2h_team_a).sum())
            st.metric("Record", f"{w}W – {len(a_bat) - w}L", f"{w / len(a_bat) * 100:.0f}% win rate")
        else:
            st.write("No matches for current filters")
    with c2:
        st.markdown(f"**When {h2h_team_b} batted first**")
        if len(b_bat):
            w = int((b_bat["winner"] == h2h_team_b).sum())
            st.metric("Record", f"{w}W – {len(b_bat) - w}L", f"{w / len(b_bat) * 100:.0f}% win rate")
        else:
            st.write("No matches for current filters")

    display_h2h = h2h.sort_values("DATE_dt", ascending=False).copy()
    display_h2h["Date"] = display_h2h["DATE_dt"].dt.strftime("%d %b %Y")
    st.dataframe(
        display_h2h[["Date", "Season", "t1", "t2", "Ground", "RESULT"]].rename(
            columns={"t1": "Batted first", "t2": "Chased"}
        ),
        use_container_width=True,
        hide_index=True,
    )
