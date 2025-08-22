from flask import Flask, render_template, request
import os
from model import (
    train_and_save,
    get_all_genres,
    get_recommendations_by_title_and_genre,
    get_popular
)

app = Flask(__name__)

def artifacts_exist():
    needed = [
        os.path.join("models", "tfidf_title.pkl"),
        os.path.join("models", "tfidf_title_matrix.pkl"),
        os.path.join("models", "anime_clean.csv"),
        os.path.join("models", "popular.csv"),
        os.path.join("models", "genres.txt"),
    ]
    return all(os.path.exists(p) for p in needed)

def ensure_artifacts():
    if not artifacts_exist():
        train_and_save()

@app.route("/")
def welcome():
    return render_template("welcome.html")

@app.route("/input", methods=["GET"])
def input_page():
    ensure_artifacts()
    genres = get_all_genres()
    return render_template("input.html", genres=genres)

@app.route("/recommend", methods=["POST"])
def recommend():
    ensure_artifacts()
    title = (request.form.get("title") or "").strip()
    top_k = int(request.form.get("top_k", 10) or 10)
    mode = request.form.get("mode", "similar")
    selected_genres = request.form.getlist("genres")
    include_adult = request.form.get("include_adult") == "1"

    # Debug print to server console to verify flow
    print(f"[MODE] {mode} | [TITLE] '{title}' | [GENRES] {selected_genres} | [ADULT] {include_adult}")

    if mode == "popular":
        recs = get_popular(
            top_k=top_k,
            selected_genres=selected_genres,
            include_adult=include_adult
        )
        used_mode = "Popular Picks"
        sort_note = "Ranked by popularity (genre-filtered)" if selected_genres else "Ranked by popularity"
        query_title = None
    else:
        # Similar by Title mode: always try title-driven recs first
        recs = []
        if title:
            recs = get_recommendations_by_title_and_genre(
                title=title,
                selected_genres=selected_genres,
                top_k=top_k,
                include_adult=include_adult
            )
            print(f"[SIMILAR] Got {len(recs)} results for query '{title}'")

        used_mode = "Similar To"
        sort_note = "Title similarity with genre boost"
        query_title = title if title else None

        if len(recs) == 0:
            # Fallback only if similarity yields nothing
            recs = get_popular(
                top_k=top_k,
                selected_genres=selected_genres,
                include_adult=include_adult
            )
            used_mode = "Popular Picks (fallback)"
            sort_note = "Fallback to popularity (genre-filtered)" if selected_genres else "Fallback to popularity"

    return render_template(
        "output.html",
        results=recs,
        query_title=query_title,
        used_mode=used_mode,
        selected_genres=selected_genres,
        sort_note=sort_note,
        include_adult=include_adult
    )

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
