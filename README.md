# 🛍️ Amazon Product Recommender — Streamlit App

Content-Based + Popularity Hybrid recommender system built with Streamlit, scikit-learn, and Plotly.

---

## 🚀 Quick Start (Local)

```bash
# 1. Clone / download this folder
# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the app
streamlit run app.py
```

The app will open at **http://localhost:8501**

---

## ☁️ Deploy to Streamlit Community Cloud (Free)

1. Push this folder to a **GitHub repo** (public or private).
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
3. Click **"New app"** → select your repo, branch, and set `app.py` as the main file.
4. Click **"Deploy"** — done! You'll get a public URL in ~2 minutes.

> No server setup, no Docker, no cost.

---

## 🗂️ File Structure

```
.
├── app.py              ← Main Streamlit application
├── requirements.txt    ← Python dependencies
└── README.md           ← This file
```

---

## 📋 Features

| Tab | Description |
|-----|-------------|
| 🔍 Recommender | Search by keyword, pick a product, get top-N hybrid recommendations |
| 📊 EDA | Dataset overview: rating, price, review, brand distributions |
| 🏆 Popularity Ranking | Top products by popularity score (cold-start fallback) |
| 🔬 Alpha Analysis | See how recommendations change as α shifts from 0 → 1 |

**Sidebar controls:**
- **α slider** — balance between content similarity and popularity
- **Popularity weights** — tune rating / reviews / bestseller / prime contributions
- **Filters** — price range, top-N count

---

## 📦 Supported JSON Formats

- **JSON array:** `[{"product_name": "...", ...}, ...]`
- **NDJSON:** one JSON object per line
- **Single object:** `{"product_name": "...", ...}`

---

## 🔑 Required / Optional Fields

| Field | Required | Notes |
|-------|----------|-------|
| `product_name` | ✅ | Primary text for TF-IDF |
| `brand` | ✅ | Used in content corpus |
| `meta_keywords` | recommended | Boosts content quality |
| `rating` | recommended | Popularity component |
| `no__of_reviews` | recommended | Popularity component |
| `sales_price` | optional | Price filter |
| `best_seller_tag__y_or_n` | optional | Popularity boost |
| `amazon_prime__y_or_n` | optional | Popularity boost |
| `parent___child_category__all` | optional | Category text |
