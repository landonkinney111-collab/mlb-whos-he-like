import numpy as np, pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

st.set_page_config(page_title="Who's He Like? MLB hitters", page_icon="⚾", layout="wide")

LABELS = {"xwoba": "xwOBA", "xba": "xBA", "xiso": "xISO", "exit_velocity": "Avg exit velo", "max_ev": "Max exit velo",
          "brl_percent": "Barrel %", "hard_hit_percent": "Hard-hit %", "k_percent": "K %", "bb_percent": "BB %",
          "whiff_percent": "Whiff %", "chase_percent": "Chase rate", "sprint_speed": "Sprint speed",
          "oaa": "Outs above avg", "arm_strength": "Arm strength"}
STYLE = ["exit_velocity", "max_ev", "brl_percent", "hard_hit_percent", "k_percent", "bb_percent",
         "whiff_percent", "chase_percent", "sprint_speed"]
FULL = STYLE + ["xwoba", "xba", "xiso", "oaa", "arm_strength"]
MODES = {"Play style": STYLE, "Style + results + defense": FULL}
POS_NAMES = {"C": "Catcher", "1B": "First base", "2B": "Second base", "3B": "Third base", "SS": "Shortstop",
             "CF": "Center field", "OF": "Corner outfield", "DH": "Designated hitter"}
MIN_SHARED, SCALE = 8, 60.0   # 100% = identical percentiles; 0% = 60 percentile points apart on average


@st.cache_data
def load():
    h = pd.read_csv("hitters2.csv")
    parts = h["player_name"].str.split(", ", n=1, expand=True)
    h["name"] = parts[1] + " " + parts[0]
    return h.reset_index(drop=True)


def alike(me, r, feats):
    rows = []
    for f in feats:
        if pd.isna(me[f]) or pd.isna(r[f]): continue
        rows.append((f, abs(me[f] - r[f]), (abs(me[f] - 50) + abs(r[f] - 50)) / 2))
    close = [x for x in rows if x[1] <= 8]
    pick = sorted(close, key=lambda x: -x[2])[:3] or sorted(rows, key=lambda x: x[1])[:3]
    return ", ".join(LABELS[f] for f, _, _ in pick)


def find_comps(h, name, year, mode, n, hide_own, one_per_player, same_pos):
    feats = MODES[mode]
    me = h[(h["name"] == name) & (h["year"] == year)].iloc[0]
    pool = h[~((h["name"] == name) & (h["year"] == year))]
    if same_pos: pool = pool[pool["pos"] == me["pos"]]
    if hide_own: pool = pool[pool["name"] != name]
    diff = pool[feats].astype(float).values - me[feats].astype(float).values
    shared = (~np.isnan(diff)).sum(axis=1)
    d = np.sqrt(np.nansum(diff ** 2, axis=1) / np.maximum(shared, 1))
    pool = pool.assign(dist=d, shared=shared)
    pool = pool[pool["shared"] >= MIN_SHARED].sort_values("dist")
    if one_per_player: pool = pool.drop_duplicates("name")
    top = pool.head(n).copy()
    top["match"] = (100 * (1 - top["dist"] / SCALE)).clip(lower=0).round(0)
    top["alike"] = [alike(me, r, feats) for _, r in top.iterrows()]
    return me, top


h = load()
qp = st.query_params
names = sorted(h["name"].unique())
default_name = qp.get("player", "Aaron Judge")
if default_name not in names: default_name = names[0]

with st.sidebar:
    st.header("Settings")
    mode = st.radio("What counts as similar?", list(MODES), index=0,
                    help="Play style: contact quality, plate discipline and speed. The other mode adds expected results and defense.")
    n = st.slider("Number of comps", 5, 20, 10)
    same_pos = st.checkbox("Only compare to the same position", value=True)
    hide_own = st.checkbox("Hide the player's own other seasons", value=True)
    one_per = st.checkbox("Show each player once", value=True)
    st.caption("The page address holds a link to exactly what you are looking at, so you can copy and share it.")

st.title("⚾ Who's He Like?")
st.caption("Pick an MLB hitter season (2016 to 2026) and find the most similar hitter seasons at his position, with the reasons they match.")

c1, c2 = st.columns([3, 1])
name = c1.selectbox("Player", names, index=names.index(default_name))
years = sorted(h[h["name"] == name]["year"].tolist(), reverse=True)
dy = int(qp.get("season", years[0])) if str(qp.get("season", "")).isdigit() else years[0]
year = c2.selectbox("Season", years, index=years.index(dy) if dy in years else 0)
st.query_params["player"], st.query_params["season"] = name, str(year)

me, top = find_comps(h, name, year, mode, n, hide_own, one_per, same_pos)
st.subheader(f"{name}, {year}  ·  {POS_NAMES.get(me['pos'], me['pos'])}")
st.caption(f"{int(me['pa'])} plate appearances")
cols = st.columns(5)
for col, f in zip(cols, ["xwoba", "brl_percent", "chase_percent", "k_percent", "sprint_speed"]):
    col.metric(LABELS[f] + " (percentile)", "n/a" if pd.isna(me[f]) else int(me[f]))

st.markdown("#### Most similar hitter seasons")
if top.empty:
    st.warning("No close matches with enough shared stats.")
else:
    show = pd.DataFrame({"Player": top["name"], "Season": top["year"], "Pos": top["pos"], "Match": top["match"],
                         "Most alike on": top["alike"], "PA": top["pa"].astype(int)})
    st.dataframe(show, hide_index=True, width="stretch",
                 column_config={"Match": st.column_config.ProgressColumn("Match", min_value=0, max_value=100, format="%d%%"),
                                "Season": st.column_config.NumberColumn(format="%d")})

    best = top.iloc[0]
    feats = [f for f in MODES[mode] if not (pd.isna(me[f]) and pd.isna(best[f]))]
    fig, ax = plt.subplots(figsize=(9, 0.38 * len(feats) + 1))
    y = np.arange(len(feats))
    ax.barh(y + 0.2, [me[f] if pd.notna(me[f]) else 0 for f in feats], 0.38, color="#1e293b", label=f"{name} {year}")
    ax.barh(y - 0.2, [best[f] if pd.notna(best[f]) else 0 for f in feats], 0.38, color="#d97706", label=f"{best['name']} {int(best['year'])}")
    ax.set_yticks(y); ax.set_yticklabels([LABELS[f] for f in feats]); ax.invert_yaxis()
    ax.set_xlim(0, 100); ax.set_xlabel("Percentile among MLB hitters that season")
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.legend(frameon=False, loc="lower right", fontsize=8)
    with st.expander(f"Side by side with the top match: {best['name']} {int(best['year'])}", expanded=True):
        st.pyplot(fig)

st.divider()
st.caption("Data: Baseball Savant percentile rankings, with positions and innings from the MLB Stats API. "
           "Covers hitters with enough playing time to appear in Savant's percentile rankings. Position is the one the player "
           "played most innings at that season (DH if under 100 innings in the field); left and right field are combined. "
           "Match: 100% means identical percentiles on every stat; each comp is compared only on the stats both players have. "
           "Built by @Cubs_Daily1.")
