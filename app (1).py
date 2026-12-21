import html
import numpy as np, pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

st.set_page_config(page_title="Positional Twins: MLB hitter comps", page_icon="⚾", layout="wide")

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
NAVY, AMBER, INK, MUTED = "#1e293b", "#d97706", "#0f172a", "#64748b"

st.markdown(f"""
<style>
.block-container {{ padding-top: 2rem; max-width: 1150px; }}
.hero {{ background:{NAVY}; border-radius:18px; padding:22px 26px; color:white; display:flex; gap:20px; align-items:center; flex-wrap:wrap; }}
.avatar {{ width:64px; height:64px; border-radius:50%; background:{AMBER}; color:white; display:flex; align-items:center; justify-content:center; font-weight:800; font-size:24px; flex:none; }}
.hero h2 {{ margin:0; font-size:28px; color:white; }}
.hero .sub {{ color:#cbd5e1; font-size:14px; margin-top:2px; }}
.chips {{ display:flex; gap:10px; margin-left:auto; flex-wrap:wrap; }}
.chip {{ background:#334155; border-radius:12px; padding:8px 14px; text-align:center; min-width:84px; }}
.chip b {{ display:block; font-size:22px; color:white; }} .chip span {{ font-size:11px; color:#cbd5e1; }}
.twin {{ border:1px solid #e2e8f0; border-radius:16px; padding:16px 18px; background:white; height:100%; }}
.twin .top {{ display:flex; gap:12px; align-items:center; }}
.twin .av {{ width:44px; height:44px; border-radius:50%; background:{NAVY}; color:white; display:flex; align-items:center; justify-content:center; font-weight:700; flex:none; }}
.twin .nm {{ font-weight:700; color:{INK}; font-size:17px; line-height:1.2; }} .twin .yr {{ color:{MUTED}; font-size:13px; }}
.twin .pct {{ margin-left:auto; font-size:30px; font-weight:800; color:{AMBER}; }}
.twin .why {{ margin-top:10px; font-size:13px; color:#334155; }} .twin .why b {{ color:{INK}; }}
.rank {{ font-size:11px; letter-spacing:.08em; color:{MUTED}; font-weight:700; }}
h4.sec {{ margin:28px 0 8px; color:{INK}; }}
</style>
""", unsafe_allow_html=True)


@st.cache_data
def load():
    h = pd.read_csv("hitters2.csv")
    parts = h["player_name"].str.split(", ", n=1, expand=True)
    h["name"] = parts[1] + " " + parts[0]
    return h.reset_index(drop=True)


def initials(name):
    bits = [b for b in name.replace(".", "").split() if b]
    return html.escape((bits[0][0] + bits[-1][0]).upper() if bits else "?")


def top_alike(me, r, feats):
    rows = [(f, abs(me[f] - r[f]), (abs(me[f] - 50) + abs(r[f] - 50)) / 2) for f in feats if pd.notna(me[f]) and pd.notna(r[f])]
    close = [x for x in rows if x[1] <= 8]
    pick = sorted(close, key=lambda x: -x[2])[:3] or sorted(rows, key=lambda x: x[1])[:3]
    return [f for f, _, _ in pick]


def find_twins(h, name, year, mode, n, hide_own, one_per_player, same_pos):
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
    top["alike_f"] = [top_alike(me, r, feats) for _, r in top.iterrows()]
    return me, top, feats


def radar(me, twin, feats, name):
    fs = [f for f in feats if pd.notna(me[f]) and pd.notna(twin[f])]
    ang = np.linspace(0, 2 * np.pi, len(fs), endpoint=False).tolist(); ang += ang[:1]
    fig, ax = plt.subplots(figsize=(5.4, 5.4), subplot_kw=dict(polar=True))
    for row, col, lab in [(me, NAVY, f"{name} {int(me['year'])}"), (twin, AMBER, f"{twin['name']} {int(twin['year'])}")]:
        v = [row[f] for f in fs]; v += v[:1]
        ax.plot(ang, v, color=col, lw=2, label=lab); ax.fill(ang, v, color=col, alpha=0.15)
    ax.set_xticks(ang[:-1]); ax.set_xticklabels([LABELS[f] for f in fs], fontsize=8)
    ax.set_ylim(0, 100); ax.set_yticks([25, 50, 75]); ax.set_yticklabels([], fontsize=6); ax.grid(color="#e2e8f0")
    ax.spines["polar"].set_color("#e2e8f0")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.06), ncol=1, frameon=False, fontsize=8.5)
    fig.tight_layout()
    return fig


h = load()
qp = st.query_params
names = sorted(h["name"].unique())
default_name = qp.get("player", "Aaron Judge")
if default_name not in names: default_name = names[0]

st.markdown(f"<h1 style='margin-bottom:0;color:{INK}'>⚾ Positional Twins</h1>", unsafe_allow_html=True)
st.caption("Pick an MLB hitter season (2016 to 2026). We find the hitters at his position whose profile looks most like his, and show where they differ.")

c1, c2, c3 = st.columns([3, 1.2, 2.6])
name = c1.selectbox("Player", names, index=names.index(default_name))
years = sorted(h[h["name"] == name]["year"].tolist(), reverse=True)
dy = int(qp["season"]) if str(qp.get("season", "")).isdigit() else years[0]
year = c2.selectbox("Season", years, index=years.index(dy) if dy in years else 0)
mode = c3.radio("Match on", list(MODES), horizontal=True,
                help="Play style: contact quality, plate discipline and speed. The other option adds expected results and defense.")
with st.expander("Fine-tune"):
    f1, f2, f3, f4 = st.columns(4)
    n = f1.slider("Twins to show", 5, 20, 10)
    same_pos = f2.checkbox("Same position only", value=True)
    hide_own = f3.checkbox("Hide his other seasons", value=True)
    one_per = f4.checkbox("Each player once", value=True)
st.query_params["player"], st.query_params["season"] = name, str(year)

me, top, feats = find_twins(h, name, year, mode, n, hide_own, one_per, same_pos)

chip_html = "".join(f"<div class='chip'><b>{'n/a' if pd.isna(me[f]) else int(me[f])}</b><span>{LABELS[f]}</span></div>"
                    for f in ["xwoba", "brl_percent", "chase_percent", "k_percent", "sprint_speed"])
st.markdown(f"""<div class='hero'><div class='avatar'>{initials(name)}</div>
<div><h2>{html.escape(name)}, {year}</h2><div class='sub'>{POS_NAMES.get(me['pos'], me['pos'])} · {int(me['pa'])} plate appearances · percentiles vs all MLB hitters</div></div>
<div class='chips'>{chip_html}</div></div>""", unsafe_allow_html=True)

if top.empty:
    st.warning("No close matches with enough shared stats.")
    st.stop()

st.markdown("<h4 class='sec'>Closest twins</h4>", unsafe_allow_html=True)
cols = st.columns(3)
for i, (col, (_, r)) in enumerate(zip(cols, top.head(3).iterrows())):
    why = ", ".join(LABELS[f] for f in r["alike_f"])
    col.markdown(f"""<div class='twin'><div class='rank'>TWIN #{i+1}</div><div class='top'><div class='av'>{initials(r['name'])}</div>
<div><div class='nm'>{html.escape(r['name'])}</div><div class='yr'>{int(r['year'])} · {r['pos']} · {int(r['pa'])} PA</div></div>
<div class='pct'>{int(r['match'])}%</div></div><div class='why'><b>Alike on:</b> {why}</div></div>""", unsafe_allow_html=True)

if len(top) > 3:
    st.markdown("<h4 class='sec'>More twins</h4>", unsafe_allow_html=True)
    rest = top.iloc[3:]
    st.dataframe(pd.DataFrame({"Player": rest["name"], "Season": rest["year"], "Pos": rest["pos"], "Match": rest["match"],
                               "Alike on": [", ".join(LABELS[f] for f in fl) for fl in rest["alike_f"]]}),
                 hide_index=True, width="stretch",
                 column_config={"Match": st.column_config.ProgressColumn("Match", min_value=0, max_value=100, format="%d%%"),
                                "Season": st.column_config.NumberColumn(format="%d")})

best = top.iloc[0]
st.markdown(f"<h4 class='sec'>{html.escape(name)} vs {html.escape(best['name'])}</h4>", unsafe_allow_html=True)
r1, r2 = st.columns([1, 1])
with r1:
    st.pyplot(radar(me, best, feats, name))
with r2:
    gaps = sorted([(f, me[f] - best[f]) for f in feats if pd.notna(me[f]) and pd.notna(best[f])], key=lambda x: -abs(x[1]))[:5]
    st.markdown("**Where they differ most**")
    for f, g in gaps:
        who, hi_v, lo_v = (name, int(me[f]), int(best[f])) if g > 0 else (best["name"], int(best[f]), int(me[f]))
        st.markdown(f"- **{LABELS[f]}**: {html.escape(who)} ranks {abs(int(round(g)))} points higher ({hi_v} vs {lo_v})")
    st.caption("Percentiles compare each player to all MLB hitters that season, so 50 is average and 99 is elite.")

st.divider()
st.caption("Data: Baseball Savant percentile rankings, with positions and innings from the MLB Stats API. Covers hitters with enough "
           "playing time to appear in Savant's percentile rankings. Position is the one a player played most innings at that season "
           "(DH if under 100 innings in the field); left and right field are combined. Match: 100% means identical percentiles on every "
           "stat; each pair is compared only on the stats both players have. Built by @Cubs_Daily1.")
