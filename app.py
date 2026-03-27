import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from collections import Counter
import nltk
from nltk.sentiment import SentimentIntensityAnalyzer
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from wordcloud import WordCloud
import warnings
warnings.filterwarnings("ignore")

nltk.download("vader_lexicon", quiet=True)
nltk.download("punkt", quiet=True)
nltk.download("stopwords", quiet=True)
nltk.download("punkt_tab", quiet=True)

st.set_page_config(page_title="GATEWAYS 2025", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@400;700;900&family=Share+Tech+Mono&display=swap');
html, body, [class*="css"] { font-family: 'Share Tech Mono', monospace; background-color: #0a0a0f; color: #00ffff; }
.stApp { background: linear-gradient(135deg, #0a0a0f 0%, #0d0d1a 50%, #0a0f0a 100%); }
h1,h2,h3 { font-family: 'Orbitron', sans-serif; }
.cyber-title { font-family:'Orbitron',sans-serif; font-size:3rem; font-weight:900;
  background: linear-gradient(90deg,#a855f7,#22d3ee,#a855f7); -webkit-background-clip:text;
  -webkit-text-fill-color:transparent; text-align:center; text-shadow:0 0 30px #ff00ff; animation: glow 2s infinite alternate; }
.cyber-subtitle { color:#ff00ff; font-family:'Orbitron',sans-serif; font-size:1rem; text-align:center; letter-spacing:4px; }
@keyframes glow { from{filter:brightness(1)} to{filter:brightness(1.4)} }
.metric-card { background:linear-gradient(135deg,rgba(0,255,255,0.05),rgba(255,0,255,0.05));
  border:1px solid #00ffff; border-radius:8px; padding:20px; text-align:center; margin:5px; }
.metric-value { font-size:2.5rem; font-weight:900; color:#00ffff; font-family:'Orbitron',sans-serif; }
.metric-label { color:#ff00ff; font-size:0.8rem; letter-spacing:2px; }
.section-header { font-family:'Orbitron',sans-serif; font-size:1.4rem; color:#00ffff;
  border-left:4px solid #ff00ff; padding-left:15px; margin:30px 0 15px 0; }
.stSidebar { background:linear-gradient(180deg,#0a0a1a,#0d0d20) !important; border-right:1px solid #ff00ff; }
.stSidebar * { color:#00ffff !important; }
[data-testid="stSidebarNav"] { display:none; }
.stSelectbox label,.stMultiSelect label { color:#ff00ff !important; }
div[data-testid="metric-container"] { background:rgba(0,255,255,0.05); border:1px solid #00ffff; border-radius:8px; padding:10px; }
.stDataFrame { border:1px solid #00ffff; }
.tag-pos { background:#001a00; border:1px solid #00ff41; color:#00ff41; padding:4px 10px; border-radius:4px; font-size:0.8rem; display:inline-block; margin:2px; }
.tag-neu { background:#001a1a; border:1px solid #00ffff; color:#00ffff; padding:4px 10px; border-radius:4px; font-size:0.8rem; display:inline-block; margin:2px; }
.tag-neg { background:#1a0000; border:1px solid #ff0040; color:#ff0040; padding:4px 10px; border-radius:4px; font-size:0.8rem; display:inline-block; margin:2px; }
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    df = pd.read_csv("C5-FestDataset - fest_dataset.csv")
    df.columns = df.columns.str.strip()
    return df

df = load_data()

STATE_COORDS = {
    "Kerala": (10.8505, 76.2711), "Tamil Nadu": (11.1271, 78.6569),
    "Karnataka": (15.3173, 75.7139), "Telangana": (18.1124, 79.0193),
    "Gujarat": (22.2587, 71.1924), "Uttar Pradesh": (26.8467, 80.9462),
    "Maharashtra": (19.7515, 75.7139), "Rajasthan": (27.0238, 74.2179),
    "Delhi": (28.7041, 77.1025),
}

def set_cyber_style(fig, ax):
    fig.patch.set_facecolor("#0a0a0f")
    ax.set_facecolor("#0d0d1a")
    ax.tick_params(colors="#00ffff", labelsize=9)
    ax.xaxis.label.set_color("#ff00ff")
    ax.yaxis.label.set_color("#ff00ff")
    ax.title.set_color("#00ffff")
    for spine in ax.spines.values():
        spine.set_edgecolor("#ff00ff")
        spine.set_linewidth(0.8)
    ax.title.set_fontsize(11)

def plot_bar(series, title, xlabel, ylabel, color="#00ffff", rot=30):
    fig, ax = plt.subplots(figsize=(7, 4))
    set_cyber_style(fig, ax)
    n = len(series)
    shades = [plt.cm.cool(0.2 + 0.6 * i / max(n-1,1)) for i in range(n)]
    bars = ax.bar(series.index, series.values, color=shades, edgecolor="none", linewidth=0)
    for bar in bars:
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.2,
                str(int(bar.get_height())), ha="center", va="bottom", color="#00ffff", fontsize=8)
    ax.set_title(title); ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
    ax.tick_params(axis="x", rotation=rot)
    plt.tight_layout()
    return fig

def plot_pie(series, title):
    colors = ["#ff00ff","#00ffff","#ff6600","#00ff41","#ffff00","#ff0040","#7700ff","#00ccff"]
    fig, ax = plt.subplots(figsize=(6, 4))
    fig.patch.set_facecolor("#0a0a0f")
    ax.set_facecolor("#0a0a0f")
    wedges, texts, autotexts = ax.pie(series.values, labels=series.index, autopct="%1.1f%%",
        colors=colors[:len(series)], startangle=140,
        wedgeprops=dict(edgecolor="#0a0a0f", linewidth=2))
    for t in texts: t.set_color("#00ffff"); t.set_fontsize(9)
    for at in autotexts: at.set_color("#0a0a0f"); at.set_fontweight("bold"); at.set_fontsize(8)
    ax.set_title(title, color="#00ffff", fontsize=11)
    plt.tight_layout()
    return fig

def draw_india_map(state_counts):
    fig, ax = plt.subplots(figsize=(8, 9))
    set_cyber_style(fig, ax)
    ax.set_xlim(68, 98); ax.set_ylim(7, 38)
    ax.set_title("STATE-WISE PARTICIPANT MAP", fontsize=12, fontweight="bold")
    ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude")
    ax.grid(True, color="#1a1a2e", linewidth=0.5, linestyle="--")

    border_coords = [
        (68.1,23.6),(69.2,22.9),(70.5,22.3),(71.5,20.7),(72.6,20.3),(73.0,19.8),
        (73.8,15.3),(74.9,14.8),(76.2,10.2),(77.5,8.1),(79.8,8.0),(80.3,9.5),
        (80.2,13.1),(80.3,15.1),(81.0,17.0),(82.2,18.8),(83.4,19.3),(85.0,20.2),
        (86.9,20.1),(88.0,21.5),(88.6,22.5),(89.0,22.9),(89.9,23.3),(91.2,24.0),
        (92.2,23.6),(93.0,24.2),(94.5,23.8),(95.0,22.0),(96.2,23.1),(97.5,23.6),
        (97.3,27.4),(96.2,28.4),(95.0,29.0),(93.5,28.1),(92.0,27.5),(90.5,27.0),
        (89.0,26.8),(88.5,26.7),(87.5,26.4),(85.0,26.5),(84.0,27.2),(82.5,27.5),
        (80.0,28.6),(79.0,29.5),(78.0,30.5),(77.2,31.5),(76.5,31.8),(75.5,32.5),
        (74.5,32.4),(73.8,33.3),(73.2,33.2),(72.4,34.5),(71.5,34.0),(70.8,31.5),
        (69.5,28.5),(68.4,27.3),(68.1,26.0),(67.8,24.5),(68.1,23.6)
    ]
    xs, ys = zip(*border_coords)
    ax.fill(xs, ys, alpha=0.04, color="#ffffff")
    ax.plot(xs, ys, color="#aaaaaa", linewidth=0.8, alpha=0.5)

    max_count = max(state_counts.values()) if state_counts else 1
    neon_colors = ["#ff00ff","#ff6600","#ffff00","#00ff41","#00ffff","#7700ff","#ff0040","#00ccff","#ff9900"]
    plotted = []
    for i, (state, (lat, lon)) in enumerate(STATE_COORDS.items()):
        count = state_counts.get(state, 0)
        if count == 0: continue
        size = 100 + (count / max_count) * 800
        color = neon_colors[i % len(neon_colors)]
        ax.scatter(lon, lat, s=size, color=color, alpha=0.85, zorder=5, edgecolors="#ffffff", linewidth=0.8)
        ax.scatter(lon, lat, s=size*2.5, color=color, alpha=0.15, zorder=4)
        ax.annotate(f"{state}\n({count})", (lon, lat), textcoords="offset points",
            xytext=(5, 5), fontsize=7, color=color, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.2", facecolor="#0a0a0f", edgecolor=color, alpha=0.8))
        plotted.append(mpatches.Patch(color=color, label=f"{state}: {count}"))

    ax.legend(handles=plotted, loc="lower right", fontsize=7,
        facecolor="#0a0a0f", edgecolor="#ff00ff", labelcolor="#00ffff", framealpha=0.9)
    plt.tight_layout()
    return fig

def analyze_sentiment(text):
    sia = SentimentIntensityAnalyzer()
    score = sia.polarity_scores(str(text))["compound"]
    if score >= 0.05: return "Positive"
    elif score <= -0.05: return "Negative"
    return "Neutral"

def get_top_words(texts, n=15):
    stop_words = set(stopwords.words("english"))
    words = []
    for text in texts:
        tokens = word_tokenize(str(text).lower())
        words.extend([w for w in tokens if w.isalpha() and w not in stop_words and len(w) > 3])
    return Counter(words).most_common(n)

st.markdown('<div class="cyber-title"> GATEWAYS 2025 </div>', unsafe_allow_html=True)
st.markdown('<div class="cyber-subtitle">NATIONAL LEVEL FEST — MISSION CONTROL DASHBOARD</div>', unsafe_allow_html=True)
st.markdown("<br>", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("### Navigation")
    st.markdown("---")
    st.markdown("[Overview](#overview)", unsafe_allow_html=True)
    st.markdown("[Participation Analysis](#participation)", unsafe_allow_html=True)
    st.markdown("[India Map](#map)", unsafe_allow_html=True)
    st.markdown("[Feedback Intel](#feedback)", unsafe_allow_html=True)
    st.markdown("[Insights](#insights)", unsafe_allow_html=True)
    st.markdown("---")
    st.markdown("**FILTERS**")
    event_filter = st.multiselect("Event Type", options=df["Event Name"].unique().tolist(), default=df["Event Name"].unique().tolist())
    state_filter = st.multiselect("State", options=df["State"].unique().tolist(), default=df["State"].unique().tolist())

dff = df[df["Event Name"].isin(event_filter) & df["State"].isin(state_filter)]

st.markdown('<a name="overview"></a>', unsafe_allow_html=True)
st.markdown('<div class="section-header">OVERVIEW — SYSTEM STATUS</div>', unsafe_allow_html=True)
c1, c2, c3, c4 = st.columns(4)
with c1:
    st.markdown(f'<div class="metric-card"><div class="metric-value">{len(dff)}</div><div class="metric-label">TOTAL PARTICIPANTS</div></div>', unsafe_allow_html=True)
with c2:
    st.markdown(f'<div class="metric-card"><div class="metric-value">{dff["College"].nunique()}</div><div class="metric-label">COLLEGES</div></div>', unsafe_allow_html=True)
with c3:
    st.markdown(f'<div class="metric-card"><div class="metric-value">{dff["State"].nunique()}</div><div class="metric-label">STATES</div></div>', unsafe_allow_html=True)
with c4:
    total_rev = dff["Amount Paid"].sum()
    st.markdown(f'<div class="metric-card"><div class="metric-value">₹{total_rev:,}</div><div class="metric-label">TOTAL REVENUE</div></div>', unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)
st.markdown('<a name="participation"></a>', unsafe_allow_html=True)
st.markdown('<div class="section-header">PARTICIPATION ANALYSIS</div>', unsafe_allow_html=True)

col1, col2 = st.columns(2)
with col1:
    event_counts = dff["Event Name"].value_counts()
    st.pyplot(plot_bar(event_counts, "EVENT-WISE PARTICIPANTS", "Event", "Count", color="#ff00ff"))
with col2:
    state_counts = dff["State"].value_counts()
    st.pyplot(plot_bar(state_counts, "STATE-WISE PARTICIPANTS", "State", "Count", color="#00ffff", rot=20))

col3, col4 = st.columns(2)
with col3:
    college_counts = dff["College"].value_counts().head(10)
    st.pyplot(plot_bar(college_counts, "TOP 10 COLLEGES", "College", "Count", color="#ff6600", rot=35))
with col4:
    type_counts = dff["Event Type"].value_counts()
    st.pyplot(plot_pie(type_counts, "INDIVIDUAL vs GROUP"))

col5, col6 = st.columns(2)
with col5:
    rev_by_event = dff.groupby("Event Name")["Amount Paid"].sum().sort_values(ascending=False)
    st.pyplot(plot_bar(rev_by_event, "REVENUE BY EVENT", "Event", "Revenue (₹)", color="#7700ff", rot=30))
with col6:
    rev_by_state = dff.groupby("State")["Amount Paid"].sum().sort_values(ascending=False)
    st.pyplot(plot_bar(rev_by_state, "REVENUE BY STATE", "State", "Revenue (₹)", color="#00ff41", rot=20))

st.markdown("<br>", unsafe_allow_html=True)
st.markdown('<a name="map"></a>', unsafe_allow_html=True)
st.markdown('<div class="section-header">INDIA PARTICIPANT MAP</div>', unsafe_allow_html=True)

state_counts_dict = dff["State"].value_counts().to_dict()
map_col1, map_col2 = st.columns([2, 1])
with map_col1:
    st.pyplot(draw_india_map(state_counts_dict))
with map_col2:
    st.markdown("**STATE LEADERBOARD**")
    state_df = pd.DataFrame({"State": list(state_counts_dict.keys()), "Participants": list(state_counts_dict.values())})
    state_df = state_df.sort_values("Participants", ascending=False).reset_index(drop=True)
    state_df.index = state_df.index + 1
    st.dataframe(state_df, use_container_width=True, height=400)

st.markdown("<br>", unsafe_allow_html=True)
st.markdown('<a name="feedback"></a>', unsafe_allow_html=True)
st.markdown('<div class="section-header">FEEDBACK INTELLIGENCE</div>', unsafe_allow_html=True)

dff = dff.copy()
dff["Sentiment"] = dff["Feedback on Fest"].apply(analyze_sentiment)

fb_col1, fb_col2 = st.columns(2)
with fb_col1:
    sent_counts = dff["Sentiment"].value_counts()
    colors_map = {"Positive": "#00ff41", "Neutral": "#00ffff", "Negative": "#ff0040"}
    fig_s, ax_s = plt.subplots(figsize=(6, 4))
    set_cyber_style(fig_s, ax_s)
    bar_colors = [colors_map.get(s, "#ffffff") for s in sent_counts.index]
    bars = ax_s.bar(sent_counts.index, sent_counts.values, color=bar_colors, edgecolor="none", linewidth=0)
    for bar in bars:
        ax_s.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.5,
                  str(int(bar.get_height())), ha="center", color="#00ffff", fontsize=10, fontweight="bold")
    ax_s.set_title("SENTIMENT DISTRIBUTION"); ax_s.set_xlabel("Sentiment"); ax_s.set_ylabel("Count")
    plt.tight_layout()
    st.pyplot(fig_s)

with fb_col2:
    rating_counts = dff["Rating"].value_counts().sort_index()
    fig_r, ax_r = plt.subplots(figsize=(6, 4))
    set_cyber_style(fig_r, ax_r)
    star_colors = ["#ff0040","#ff6600","#ffff00","#00ff41","#00ffff"]
    bars = ax_r.bar(rating_counts.index, rating_counts.values,
                    color=star_colors[:len(rating_counts)], edgecolor="#ff00ff", linewidth=0.8)
    for bar in bars:
        ax_r.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.3,
                  str(int(bar.get_height())), ha="center", color="#00ffff", fontsize=10, fontweight="bold")
    ax_r.set_title("RATING DISTRIBUTION (1–5 STARS)"); ax_r.set_xlabel("Rating ⭐"); ax_r.set_ylabel("Count")
    ax_r.set_xticks([1,2,3,4,5])
    plt.tight_layout()
    st.pyplot(fig_r)

st.markdown("**TOP KEYWORDS IN FEEDBACK**")
top_words = get_top_words(dff["Feedback on Fest"].tolist())
word_html = ""
colors_w = ["#ff00ff","#00ffff","#ff6600","#00ff41","#ffff00"]
for i, (word, count) in enumerate(top_words):
    c = colors_w[i % len(colors_w)]
    word_html += f'<span style="background:rgba(0,0,0,0.5);border:1px solid {c};color:{c};padding:5px 12px;border-radius:4px;margin:3px;display:inline-block;font-size:0.9rem">{word} ({count})</span>'
st.markdown(word_html, unsafe_allow_html=True)

st.markdown("**FEEDBACK WORD CLOUD**")
wc_text = " ".join(dff["Feedback on Fest"].astype(str).tolist())
wc = WordCloud(
    width=900, height=350,
    background_color="#0a0a0f",
    colormap="cool",
    stopwords=set(stopwords.words("english")),
    max_words=80,
    prefer_horizontal=0.8
).generate(wc_text)
fig_wc, ax_wc = plt.subplots(figsize=(10, 4))
fig_wc.patch.set_facecolor("#0a0a0f")
ax_wc.imshow(wc, interpolation="bilinear")
ax_wc.axis("off")
plt.tight_layout()
st.pyplot(fig_wc)
avg_rating = dff.groupby("Event Name")["Rating"].mean().round(2).sort_values(ascending=False)
fig_avg, ax_avg = plt.subplots(figsize=(8, 4))
set_cyber_style(fig_avg, ax_avg)
n2 = len(avg_rating)
shades2 = [plt.cm.cool(0.2 + 0.6 * i / max(n2-1,1)) for i in range(n2)]
bars = ax_avg.barh(avg_rating.index, avg_rating.values, color=shades2, edgecolor="none", linewidth=0)
for bar in bars:
    ax_avg.text(bar.get_width()+0.02, bar.get_y()+bar.get_height()/2,
                f"{bar.get_width():.2f}", va="center", color="#00ffff", fontsize=9)
ax_avg.set_title("AVG RATING PER EVENT"); ax_avg.set_xlabel("Avg Rating"); ax_avg.set_xlim(0, 5.5)
plt.tight_layout()
st.pyplot(fig_avg)

st.markdown("<br>", unsafe_allow_html=True)
st.markdown('<a name="insights"></a>', unsafe_allow_html=True)
st.markdown('<div class="section-header">KEY INSIGHTS</div>', unsafe_allow_html=True)

ins1, ins2, ins3 = st.columns(3)
with ins1:
    top_event = dff["Event Name"].value_counts().idxmax()
    top_event_n = dff["Event Name"].value_counts().max()
    st.markdown(f'<div class="metric-card"><div class="metric-value" style="font-size:1.2rem">{top_event}</div><div class="metric-label">🔥 MOST POPULAR EVENT ({top_event_n} participants)</div></div>', unsafe_allow_html=True)
with ins2:
    top_college = dff["College"].value_counts().idxmax()
    top_college_n = dff["College"].value_counts().max()
    st.markdown(f'<div class="metric-card"><div class="metric-value" style="font-size:1.2rem">{top_college}</div><div class="metric-label">🏫 TOP COLLEGE ({top_college_n} participants)</div></div>', unsafe_allow_html=True)
with ins3:
    avg_r = dff["Rating"].mean()
    pos_pct = round(len(dff[dff["Sentiment"]=="Positive"])/len(dff)*100, 1)
    st.markdown(f'<div class="metric-card"><div class="metric-value">{avg_r:.1f}⭐</div><div class="metric-label">AVG RATING | {pos_pct}% POSITIVE FEEDBACK</div></div>', unsafe_allow_html=True)

# st.markdown("<br>")
sent_by_event = dff.groupby(["Event Name","Sentiment"]).size().unstack(fill_value=0)
fig_se, ax_se = plt.subplots(figsize=(10, 4))
set_cyber_style(fig_se, ax_se)
x = np.arange(len(sent_by_event.index))
w = 0.25
cols_sent = {"Positive":"#39d353","Neutral":"#4fc3f7","Negative":"#ef5350"}
for i, (col, col_color) in enumerate(cols_sent.items()):
    if col in sent_by_event.columns:
        ax_se.bar(x + i*w, sent_by_event[col], w, label=col, color=col_color, edgecolor="#0a0a0f", linewidth=0.5, alpha=0.9)
ax_se.set_xticks(x+w); ax_se.set_xticklabels(sent_by_event.index, rotation=25, ha="right", fontsize=8)
ax_se.set_title("SENTIMENT BREAKDOWN BY EVENT"); ax_se.set_ylabel("Count")
ax_se.legend(facecolor="#0a0a0f", edgecolor="#ff00ff", labelcolor="#00ffff")
plt.tight_layout()
st.pyplot(fig_se)

st.markdown("**📋 FULL PARTICIPANT DATA**")
st.dataframe(dff[["Student Name","College","State","Event Name","Event Type","Amount Paid","Rating","Sentiment"]].reset_index(drop=True), use_container_width=True, height=300)

st.markdown('<div style="text-align:center;color:#ff00ff;font-family:Orbitron,sans-serif;font-size:0.8rem;letter-spacing:3px">GATEWAYS 2025 </div>', unsafe_allow_html=True)