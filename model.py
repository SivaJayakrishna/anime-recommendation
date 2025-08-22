import os
import pandas as pd
import numpy as np
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

ARTIFACT_DIR = "models"
ANIME_CSV = "anime.csv"
RATING_CSV = "rating.csv"

# Artifacts
TFIDF_TITLE_PATH = os.path.join(ARTIFACT_DIR, "tfidf_title.pkl")
TFIDF_MATRIX_PATH = os.path.join(ARTIFACT_DIR, "tfidf_title_matrix.pkl")  # joblib dump of sparse matrix
ANIME_CLEAN_PATH = os.path.join(ARTIFACT_DIR, "anime_clean.csv")
POPULAR_PATH = os.path.join(ARTIFACT_DIR, "popular.csv")
GENRE_LIST_PATH = os.path.join(ARTIFACT_DIR, "genres.txt")

# Adult content detector (expand if needed)
ADULT_GENRES = {"hentai", "ecchi", "yaoi", "yuri", "bdsm", "adult"}

os.makedirs(ARTIFACT_DIR, exist_ok=True)

def load_data(anime_path=ANIME_CSV, rating_path=RATING_CSV):
    anime = pd.read_csv(anime_path)
    ratings = pd.read_csv(rating_path)
    return anime, ratings

def clean_anime(anime: pd.DataFrame) -> pd.DataFrame:
    df = anime.copy()
    if "name" not in df.columns:
        raise ValueError("anime.csv must include a 'name' column.")
    df["genre"] = df.get("genre", "").fillna("")
    df["type"] = df.get("type", "").fillna("")
    df["rating"] = pd.to_numeric(df.get("rating", np.nan), errors="coerce")
    if "anime_id" not in df.columns:
        df["anime_id"] = np.arange(1, len(df) + 1)

    # Title-only text for similarity (clean signal)
    df["title_text"] = df["name"].fillna("").astype(str).str.lower()

    # Genre tokens
    df["genre_list"] = df["genre"].fillna("").apply(
        lambda s: [g.strip().lower() for g in str(s).split(",") if g.strip() != ""]
    )
    df = df.reset_index(drop=True)
    return df

def build_tfidf_title(df: pd.DataFrame):
    # Title-only TF-IDF with unigrams + bigrams helps fuzzy/partial matches
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1,2), max_features=40000)
    tfidf = vectorizer.fit_transform(df["title_text"])
    return vectorizer, tfidf

def compute_popularity(ratings: pd.DataFrame) -> pd.DataFrame:
    r = ratings.copy()
    if "rating" in r.columns:
        r = r[r["rating"] >= 0]  # Kaggle unknowns are -1
    else:
        return pd.DataFrame(columns=["anime_id", "num_ratings", "avg_rating", "score"])
    pop = (
        r.groupby("anime_id")["rating"]
        .agg(["count", "mean"])
        .rename(columns={"count": "num_ratings", "mean": "avg_rating"})
        .reset_index()
    )
    if len(pop) == 0:
        pop["score"] = []
        return pop
    m = pop["num_ratings"].quantile(0.80)
    C = pop["avg_rating"].mean()

    def weighted_score(row):
        v = row["num_ratings"]; R = row["avg_rating"]
        return (v / (v + m)) * R + (m / (v + m)) * C if v > 0 and m > 0 else (R if v > 0 else 0)

    pop["score"] = pop.apply(weighted_score, axis=1)
    return pop.sort_values("score", ascending=False).reset_index(drop=True)

def save_artifacts(title_vec, tfidf_title, anime_df, popular_df, genres):
    joblib.dump(title_vec, TFIDF_TITLE_PATH)
    # Save the sparse TF-IDF matrix via joblib (works without SciPy)
    joblib.dump(tfidf_title, TFIDF_MATRIX_PATH)
    anime_df.to_csv(ANIME_CLEAN_PATH, index=False)
    popular_df.to_csv(POPULAR_PATH, index=False)
    with open(GENRE_LIST_PATH, "w", encoding="utf-8") as f:
        for g in genres:
            f.write(g + "\n")

def train_and_save():
    print("Loading data...")
    anime, ratings = load_data()
    print("Cleaning anime...")
    anime_clean = clean_anime(anime)
    print("Building TF-IDF (title-only)...")
    title_vec, tfidf_title = build_tfidf_title(anime_clean)
    print("Computing popularity...")
    popular_df = compute_popularity(ratings)
    all_genres = sorted({g for lst in anime_clean["genre_list"] for g in lst})
    print("Saving artifacts...")
    save_artifacts(title_vec, tfidf_title, anime_clean, popular_df, all_genres)
    print("Done. Artifacts saved in 'models/'.")

def load_artifacts():
    title_vec = joblib.load(TFIDF_TITLE_PATH)
    tfidf_title = joblib.load(TFIDF_MATRIX_PATH)
    anime_df = pd.read_csv(ANIME_CLEAN_PATH)
    anime_df["genre_list"] = anime_df["genre"].fillna("").apply(
        lambda s: [g.strip().lower() for g in str(s).split(",") if g.strip() != ""]
    )
    popular_df = pd.read_csv(POPULAR_PATH)
    genres = []
    if os.path.exists(GENRE_LIST_PATH):
        with open(GENRE_LIST_PATH, "r", encoding="utf-8") as f:
            genres = [line.strip() for line in f if line.strip()]
    return title_vec, tfidf_title, anime_df, popular_df, genres

def _best_seed_index_from_title(title, anime_df):
    # Exact -> substring -> token overlap
    t = (title or "").strip().lower()
    if not t:
        return None
    name_to_idx = {n.lower(): i for i, n in enumerate(anime_df["name"].fillna("").astype(str))}
    if t in name_to_idx:
        return name_to_idx[t]
    contains = anime_df[anime_df["name"].astype(str).str.lower().str.contains(t, na=False)]
    if not contains.empty:
        return contains.index[0]
    q_tokens = set(t.split())
    if len(q_tokens) == 0:
        return None
    def token_score(name):
        tokens = set(str(name).lower().split())
        return len(tokens & q_tokens)
    scores = anime_df["name"].apply(token_score)
    best = scores.idxmax()
    return best if scores.loc[best] > 0 else None

def get_recommendations_by_title_and_genre(title, selected_genres=None, top_k=10, include_adult=False):
    """
    Title-driven recommendations:
    - If a seed title is found, compute cosine(seed, corpus).
    - Else, vectorize the free-form query and compute cosine(query, corpus).
    - Apply soft genre boost (no hard exclusion) and adult filter (default off).
    """
    title_vec, tfidf_title, anime_df, _, _ = load_artifacts()

    # 1) Try to anchor to an existing title
    seed_idx = _best_seed_index_from_title(title, anime_df)

    if seed_idx is not None:
        seed_vec = tfidf_title[seed_idx]
        sims = cosine_similarity(seed_vec, tfidf_title).ravel()
        order = np.argsort(-sims)
        # Skip exact self index
        indices = [i for i in order if i != seed_idx]
    else:
        # 2) Free-form query to corpus
        q = (title or "").strip().lower()
        if not q:
            return []
        query_vec = title_vec.transform([q])
        sims = cosine_similarity(query_vec, tfidf_title).ravel()
        order = np.argsort(-sims)
        indices = list(order)

    sel = set([g.strip().lower() for g in (selected_genres or []) if g.strip()])
    adult_block = not include_adult

    results = []
    for i in indices:
        genres_i = set(anime_df.iloc[i]["genre_list"])
        if adult_block and len(genres_i & ADULT_GENRES) > 0:
            continue

        base_sim = float(sims[i])

        # Soft genre boost
        bonus = 0.0
        if sel:
            matches = len(sel & genres_i)
            bonus = min(matches * 0.05, 0.25)

        final_score = base_sim + bonus
        rec = anime_df.iloc[i][["name", "genre", "type", "rating"]].to_dict()
        rec["similarity"] = base_sim
        rec["genre_bonus"] = bonus
        rec["final_score"] = final_score
        results.append(rec)

        if len(results) >= top_k:
            break

    return results

def get_popular(top_k=10, selected_genres=None, include_adult=False):
    _, _, anime_df, popular_df, _ = load_artifacts()
    merged = popular_df.merge(anime_df[["anime_id", "name", "genre", "type", "rating"]], on="anime_id", how="left")

    def is_adult_row(genre_str):
        lst = [g.strip().lower() for g in str(genre_str).split(",") if g.strip()]
        return len(ADULT_GENRES.intersection(lst)) > 0

    if not include_adult:
        merged = merged[~merged["genre"].apply(is_adult_row)]

    if selected_genres:
        sel = set([g.strip().lower() for g in selected_genres if g.strip()])
        if len(sel) > 0:
            def has_any(s):
                lst = [g.strip().lower() for g in str(s).split(",") if g.strip()]
                return len(sel.intersection(lst)) > 0
            merged = merged[merged["genre"].apply(has_any)]

    merged = merged.sort_values(["score", "avg_rating"], ascending=[False, False])
    cols = ["name", "genre", "type", "rating", "score", "num_ratings", "avg_rating"]
    merged = merged[cols].head(top_k)
    return merged.to_dict(orient="records")

def get_all_genres():
    _, _, _, _, genres = load_artifacts()
    return genres

if __name__ == "__main__":
    train_and_save()
