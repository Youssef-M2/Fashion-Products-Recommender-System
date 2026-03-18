import json
import re
import warnings
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MinMaxScaler

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Product Recommender",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# CUSTOM CSS
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

    .hero {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
        border-radius: 16px;
        padding: 2rem 2.5rem;
        margin-bottom: 1.8rem;
        color: white;
    }
    .hero h1 { font-size: 2rem; font-weight: 800; margin: 0 0 0.3rem 0; }
    .hero p  { font-size: 1rem; opacity: 0.75; margin: 0; }

    .metric-row { display: flex; gap: 1rem; margin-bottom: 1.5rem; flex-wrap: wrap; }
    .metric-card {
        background: white; border-radius: 12px;
        padding: 1rem 1.4rem; flex: 1; min-width: 130px;
        box-shadow: 0 2px 12px rgba(0,0,0,0.07);
        border-left: 4px solid #0f3460;
    }
    .metric-card .label { font-size: 0.72rem; color: #888; text-transform: uppercase; letter-spacing: 0.5px; }
    .metric-card .value { font-size: 1.6rem; font-weight: 700; color: #1a1a2e; line-height: 1.2; }

    .query-card {
        background: linear-gradient(135deg, #e8f4fd, #d1ecf1);
        border-radius: 12px; padding: 1.2rem 1.6rem;
        margin-bottom: 1.4rem; border: 1px solid #bee5eb;
    }
    .query-card h4 { margin: 0 0 0.4rem 0; color: #0c5460; font-size: 0.85rem; }
    .query-card .pname { font-size: 1.05rem; font-weight: 700; color: #1a1a2e; }
    .query-card .pmeta { font-size: 0.82rem; color: #555; margin-top: 0.3rem; }

    .rec-card {
        background: white; border-radius: 12px;
        padding: 1rem 1.3rem; margin-bottom: 0.75rem;
        box-shadow: 0 2px 10px rgba(0,0,0,0.06);
        border: 1px solid #eee;
        display: flex; align-items: center; gap: 1rem;
    }
    .rec-rank {
        background: #0f3460; color: white;
        border-radius: 50%; width: 32px; height: 32px;
        line-height: 32px; text-align: center;
        font-size: 0.82rem; font-weight: 700; flex-shrink: 0;
    }
    .rec-body { flex: 1; }
    .rec-name  { font-weight: 700; font-size: 0.95rem; color: #1a1a2e; }
    .rec-meta  { font-size: 0.78rem; color: #777; margin-top: 0.15rem; }
    .rec-scores { font-size: 0.72rem; color: #aaa; margin-top: 0.3rem; }

    .badge { display: inline-block; padding: 2px 8px; border-radius: 20px; font-size: 0.7rem; font-weight: 600; margin-right: 4px; }
    .badge-bs { background: #fff3cd; color: #856404; }
    .badge-pr { background: #cce5ff; color: #004085; }

    .score-bar-bg   { background: #f0f0f0; border-radius: 6px; height: 6px; margin-top: 6px; max-width: 220px; }
    .score-bar-fill { height: 6px; border-radius: 6px; background: linear-gradient(90deg, #0f3460, #e94560); }

    .step-label {
        font-size: 0.78rem; font-weight: 700; letter-spacing: 0.6px;
        color: #0f3460; text-transform: uppercase; margin-bottom: 0.4rem;
    }

    div[data-testid="stButton"] > button {
        background: linear-gradient(135deg, #0f3460, #e94560);
        color: white; border: none; border-radius: 10px;
        padding: 0.65rem 2.5rem; font-weight: 700; font-size: 1rem;
        cursor: pointer; transition: opacity .15s;
    }
    div[data-testid="stButton"] > button:hover { opacity: 0.88; }

    .upload-zone {
        border: 2px dashed #0f3460; border-radius: 14px;
        padding: 2rem; text-align: center;
        background: #f0f4ff; margin: 1rem 0;
    }
    .upload-zone h3 { color: #0f3460; margin-bottom: 0.4rem; }
    .upload-zone p  { color: #666; font-size: 0.88rem; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────
def extract_category(value):
    if isinstance(value, dict):
        return " ".join(value.keys())
    return str(value) if pd.notna(value) else ""


def safe_float(val, default=0.0):
    try:
        if isinstance(val, dict):
            return default
        cleaned = re.sub(r"[^\d.]", "", str(val))
        return float(cleaned) if cleaned else default
    except Exception:
        return default


@st.cache_data(show_spinner=False)
def load_json(content: bytes) -> pd.DataFrame:
    text = content.decode("utf-8").strip()
    records = []
    try:
        data = json.loads(text)
        records = data if isinstance(data, list) else [data]
    except json.JSONDecodeError:
        for line in text.splitlines():
            line = line.strip()
            if line:
                try:
                    records.append(json.loads(line))
                except Exception:
                    pass
    if not records:
        raise ValueError("Could not parse JSON.")
    return pd.DataFrame(records)


@st.cache_data(show_spinner=False)
def preprocess(_df: pd.DataFrame) -> pd.DataFrame:
    df = _df.copy()
    df["product_name"]  = df.get("product_name",  pd.Series(dtype=str)).fillna("")
    df["brand"]         = df.get("brand",          pd.Series(dtype=str)).fillna("Unknown")
    df["meta_keywords"] = df.get("meta_keywords",  pd.Series(dtype=str)).fillna("")
    df["seller_name"]   = df.get("seller_name",    pd.Series(dtype=str)).fillna("")

    cat_col = next((c for c in ["parent___child_category__all",
                                 "sales_rank_in_parent_category"] if c in df.columns), None)
    df["category_text"] = df[cat_col].apply(extract_category) if cat_col else ""

    df["rating"]        = df.get("rating",              pd.Series(dtype=str)).apply(safe_float)
    df["num_reviews"]   = df.get("no__of_reviews",      pd.Series(dtype=str)).apply(safe_float)
    df["sales_price"]   = df.get("sales_price",         pd.Series(dtype=str)).apply(safe_float)
    df["is_bestseller"] = (df.get("best_seller_tag__y_or_n", pd.Series(dtype=str))
                             .str.upper().eq("Y").astype(int))
    df["is_prime"]      = (df.get("amazon_prime__y_or_n", pd.Series(dtype=str))
                             .str.upper().eq("Y").astype(int))

    df["content_corpus"] = (
        df["product_name"] + " " + df["brand"] + " " +
        df["meta_keywords"] + " " + df["category_text"] + " " + df["seller_name"]
    ).str.lower()\
     .str.replace(r"[^a-z0-9 ]", " ", regex=True)\
     .str.replace(r" +", " ", regex=True).str.strip()

    def first_cat(txt):
        txt = str(txt).strip()
        if not txt or txt == "nan":
            return "Uncategorized"
        return txt.split()[0].title()[:30]

    df["_category"] = df["category_text"].apply(first_cat)
    df["brand"]     = df["brand"].replace("", "Unknown")

    return df[df["product_name"].str.strip().ne("")].reset_index(drop=True)


@st.cache_resource(show_spinner=False)
def build_tfidf(_df: pd.DataFrame):
    vec = TfidfVectorizer(
        analyzer="word", ngram_range=(1, 2),
        min_df=max(1, int(len(_df) * 0.005)),
        max_df=0.90, max_features=15_000, sublinear_tf=True,
    )
    mat = vec.fit_transform(_df["content_corpus"])
    return vec, mat


def compute_popularity(df, wr=0.40, wrv=0.35, wbs=0.15, wpr=0.10):
    sc  = MinMaxScaler()
    rn  = sc.fit_transform(df[["rating"]]).flatten()
    rvn = sc.fit_transform(np.log1p(df["num_reviews"].values).reshape(-1, 1)).flatten()
    return wr * rn + wrv * rvn + wbs * df["is_bestseller"].values + wpr * df["is_prime"].values


def recommend(idx, df, mat, alpha, price_min, price_max, brand_filter, top_n):
    cos    = cosine_similarity(mat[idx], mat).flatten()
    cos_n  = cos / cos.max() if cos.max() > 0 else cos
    hybrid = alpha * cos_n + (1 - alpha) * df["popularity_score"].values
    mask   = np.ones(len(df), dtype=bool)
    mask[idx] = False
    if price_min: mask &= df["sales_price"].values >= price_min
    if price_max: mask &= df["sales_price"].values <= price_max
    if brand_filter:
        mask &= df["brand"].str.lower().isin([b.lower() for b in brand_filter]).values
    hybrid[~mask] = -1
    top_idx = np.argsort(hybrid)[::-1][:top_n]
    out = df.loc[top_idx].copy()
    out["content_sim"]  = cos[top_idx].round(4)
    out["hybrid_score"] = hybrid[top_idx].round(4)
    out.index = range(1, len(out) + 1)
    return out


# ─────────────────────────────────────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
  <h1>🛍️ Amazon Product Recommender</h1>
  <p>Content-Based + Popularity Hybrid &nbsp;·&nbsp; TF-IDF &nbsp;·&nbsp; Cosine Similarity</p>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Model Controls")
    alpha = st.slider("α — Content Weight", 0.0, 1.0, 0.65, 0.05,
                      help="α=1 → pure content · α=0 → pure popularity")
    c1, c2 = st.columns(2)
    c1.metric("Content",    f"{int(alpha * 100)}%")
    c2.metric("Popularity", f"{int((1 - alpha) * 100)}%")

    st.markdown("---")
    st.markdown("### 🔢 Popularity Weights")
    wr  = st.slider("Rating",     0.0, 1.0, 0.40, 0.05)
    wrv = st.slider("Reviews",    0.0, 1.0, 0.35, 0.05)
    wbs = st.slider("Bestseller", 0.0, 1.0, 0.15, 0.05)
    wpr = st.slider("Prime",      0.0, 1.0, 0.10, 0.05)
    total_w = wr + wrv + wbs + wpr
    if abs(total_w - 1.0) > 0.01:
        st.warning(f"⚠️ Weights sum to {total_w:.2f} (ideally 1.0)")

    st.markdown("---")
    st.markdown("### 🎯 Result Filters")
    top_n     = st.slider("Top-N Results", 3, 20, 10)
    price_min = st.number_input("Min Price (₹)", 0, value=0, step=50)
    price_max = st.number_input("Max Price (₹)", 0, value=0, step=50)
    price_min = None if price_min == 0 else price_min
    price_max = None if price_max == 0 else price_max

    st.markdown("---")
    st.caption("Built with Streamlit · scikit-learn · Plotly")


# ─────────────────────────────────────────────────────────────────────────────
# FILE UPLOAD
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("## 📂 Upload Your Dataset")
st.markdown("""
<div class="upload-zone">
  <h3>📎 Drop your JSON file here</h3>
  <p>Supports: JSON array <code>[{...}]</code> · NDJSON / LDJSON · Single object</p>
</div>
""", unsafe_allow_html=True)

uploaded = st.file_uploader("", type=["json", "ldjson", "jsonl"], label_visibility="collapsed")
if uploaded is None:
    st.info("👆 Upload a JSON file to get started.")
    st.stop()


# ─────────────────────────────────────────────────────────────────────────────
# LOAD & BUILD MODEL
# ─────────────────────────────────────────────────────────────────────────────
with st.spinner("⚙️ Loading dataset and building model…"):
    try:
        raw_df = load_json(uploaded.read())
        df     = preprocess(raw_df)
        df["popularity_score"] = compute_popularity(df, wr, wrv, wbs, wpr)
        tfidf_model, tfidf_mat = build_tfidf(df)
    except Exception as e:
        st.error(f"❌ Error loading file: {e}")
        st.stop()

brand_list = sorted(df["brand"].dropna().unique().tolist())
cat_list   = ["All Categories"] + sorted(df["_category"].dropna().unique().tolist())

# ─────────────────────────────────────────────────────────────────────────────
# KPI BAR
# ─────────────────────────────────────────────────────────────────────────────
avg_r = df.loc[df["rating"] > 0, "rating"].mean()
st.markdown(f"""
<div class="metric-row">
  <div class="metric-card"><div class="label">Total Products</div><div class="value">{len(df):,}</div></div>
  <div class="metric-card"><div class="label">Unique Brands</div><div class="value">{df['brand'].nunique():,}</div></div>
  <div class="metric-card"><div class="label">Avg Rating</div><div class="value">{avg_r:.1f} ⭐</div></div>
  <div class="metric-card"><div class="label">Bestsellers</div><div class="value">{df['is_bestseller'].sum():,}</div></div>
  <div class="metric-card"><div class="label">Vocab Size</div><div class="value">{len(tfidf_model.vocabulary_):,}</div></div>
</div>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# PRODUCT SELECTION
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("## 🔍 Find Similar Products")

# ── Step 1 ────────────────────────────────────────────────────────────────────
st.markdown('<p class="step-label">Step 1 — Filter the catalogue</p>', unsafe_allow_html=True)
col1, col2, col3 = st.columns(3)

with col1:
    sel_cat = st.selectbox("📂 Category", cat_list)
with col2:
    sel_brand = st.selectbox("🏷️ Brand", ["All Brands"] + brand_list)
with col3:
    sort_by = st.selectbox("📊 Sort by", ["Popularity ↓", "Rating ↓", "Price ↑", "Price ↓", "Reviews ↓"])

filtered = df.copy()
if sel_cat != "All Categories":
    filtered = filtered[filtered["_category"] == sel_cat]
if sel_brand != "All Brands":
    filtered = filtered[filtered["brand"] == sel_brand]

sort_map = {
    "Popularity ↓": ("popularity_score", False),
    "Rating ↓":     ("rating",            False),
    "Price ↑":      ("sales_price",       True),
    "Price ↓":      ("sales_price",       False),
    "Reviews ↓":    ("num_reviews",       False),
}
s_col, s_asc = sort_map[sort_by]
filtered = filtered.sort_values(s_col, ascending=s_asc).reset_index(drop=True)

if filtered.empty:
    st.warning("⚠️ No products match those filters — try a different category or brand.")
    st.stop()

# ── Step 2 ────────────────────────────────────────────────────────────────────
st.markdown('<p class="step-label" style="margin-top:1.2rem;">Step 2 — Pick a product</p>', unsafe_allow_html=True)

search_col, _ = st.columns([3, 2])
with search_col:
    kw = st.text_input("🔎 Type to search within list", placeholder="e.g. cotton, saree, blouse…")

product_options = {
    f"{row['product_name'][:70]}  |  ₹{row['sales_price']:.0f}  |  ⭐ {row['rating']}": orig_idx
    for orig_idx, row in filtered.iterrows()
}
if kw:
    product_options = {k: v for k, v in product_options.items() if kw.lower() in k.lower()}

if not product_options:
    st.warning("No products match that keyword. Clear the search or adjust filters.")
    st.stop()

sel_label = st.selectbox(f"Select a product ({len(product_options):,} shown)", list(product_options.keys()))
sel_idx   = product_options[sel_label]

# ── Step 3 ────────────────────────────────────────────────────────────────────
st.markdown('<p class="step-label" style="margin-top:1.2rem;">Step 3 — Recommendation options</p>', unsafe_allow_html=True)

opt_col, _ = st.columns([3, 2])
with opt_col:
    brand_sel = st.multiselect("Filter recommendations by brand (optional)", options=brand_list)

st.markdown("<br>", unsafe_allow_html=True)
run_btn = st.button("✨  Show Recommendations")

# ── Selected product preview ──────────────────────────────────────────────────
q        = df.loc[sel_idx]
bs_badge = '<span class="badge badge-bs">🏆 Bestseller</span>' if q["is_bestseller"] else ""
pr_badge = '<span class="badge badge-pr">🔵 Prime</span>'      if q["is_prime"]      else ""

st.markdown(f"""
<div class="query-card">
  <h4>📌 Selected product</h4>
  <div class="pname">{q['product_name']}</div>
  <div class="pmeta">
    🏷 {q['brand']} &nbsp;·&nbsp; ₹{q['sales_price']:.0f}
    &nbsp;·&nbsp; ⭐ {q['rating']} &nbsp;·&nbsp; 👥 {int(q['num_reviews'])} reviews
    &nbsp; {bs_badge} {pr_badge}
  </div>
</div>
""", unsafe_allow_html=True)

if not run_btn:
    st.info("👆 Click **Show Recommendations** to find similar products.")
    st.stop()


# ─────────────────────────────────────────────────────────────────────────────
# RECOMMENDATIONS
# ─────────────────────────────────────────────────────────────────────────────
with st.spinner("🤖 Computing recommendations…"):
    results = recommend(sel_idx, df, tfidf_mat, alpha,
                        price_min, price_max, brand_sel or None, top_n)

if results.empty:
    st.warning("No recommendations found. Try relaxing the price or brand filters.")
    st.stop()

st.markdown(f"### ✅ Top {len(results)} Recommendations")

for rank, row in results.iterrows():
    bs  = '<span class="badge badge-bs">🏆 Bestseller</span>' if row["is_bestseller"] else ""
    pr  = '<span class="badge badge-pr">🔵 Prime</span>'      if row["is_prime"]      else ""
    bw  = int(row["hybrid_score"] * 100)

    st.markdown(f"""
    <div class="rec-card">
      <div class="rec-rank">{rank}</div>
      <div class="rec-body">
        <div class="rec-name">{row['product_name'][:90]}</div>
        <div class="rec-meta">
          🏷 {row['brand']} &nbsp;·&nbsp; ₹{row['sales_price']:.0f}
          &nbsp;·&nbsp; ⭐ {row['rating']} &nbsp;·&nbsp; 👥 {int(row['num_reviews'])} reviews
          &nbsp; {bs} {pr}
        </div>
        <div class="rec-scores">
          Content sim: <b>{row['content_sim']:.3f}</b>
          &nbsp;|&nbsp; Popularity: <b>{row['popularity_score']:.3f}</b>
          &nbsp;|&nbsp; Hybrid: <b>{row['hybrid_score']:.3f}</b>
        </div>
        <div class="score-bar-bg">
          <div class="score-bar-fill" style="width:{bw}%"></div>
        </div>
      </div>
    </div>
    """, unsafe_allow_html=True)

# ── Score breakdown chart ─────────────────────────────────────────────────────
st.markdown("#### 📊 Score Breakdown")
fig = go.Figure(data=[
    go.Bar(
        name=f"Content (α={alpha})",
        x=[n[:45] for n in results["product_name"]],
        y=(alpha * results["content_sim"]).tolist(),
        marker_color="#0f3460",
    ),
    go.Bar(
        name=f"Popularity (1-α={1 - alpha:.2f})",
        x=[n[:45] for n in results["product_name"]],
        y=((1 - alpha) * results["popularity_score"]).tolist(),
        marker_color="#e94560",
    ),
])
fig.update_layout(
    barmode="stack", height=380,
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    margin=dict(l=10, r=10, t=30, b=130),
    xaxis_tickangle=-40,
)
st.plotly_chart(fig, use_container_width=True)

# ── Download ──────────────────────────────────────────────────────────────────
csv = results[["product_name", "brand", "sales_price", "rating",
               "num_reviews", "content_sim", "popularity_score", "hybrid_score"]]\
             .to_csv(index_label="rank")
st.download_button("⬇️ Download as CSV", csv,
                   file_name="recommendations.csv", mime="text/csv")
