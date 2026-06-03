# =============================================================================
#  Movie Recommendation System  (Content-Based Filtering)
# -----------------------------------------------------------------------------
#  Technique : TF-IDF Vectorization  +  Cosine Similarity
#  Libraries : pandas, numpy, scikit-learn, streamlit
#
#  How it works (high level):
#    1. Read movies.csv into a pandas DataFrame.
#    2. Combine each movie's text columns (genres, director, cast, keywords,
#       overview) into one "tags" string  -> this is our feature engineering.
#    3. Convert those tags into numeric vectors using TF-IDF.
#    4. Measure how similar every movie is to every other movie using
#       cosine similarity.
#    5. For a movie the user picks, return the 5 most similar movies.
#
#  Run with:
#       py -m pip install -r requirements.txt
#       py -m streamlit run app.py
# =============================================================================

import os                                   # to build a safe path to movies.csv
import pandas as pd                         # data loading and handling
import numpy as np                          # numerical helper (used lightly)
import streamlit as st                      # the web UI framework
from sklearn.feature_extraction.text import TfidfVectorizer   # text -> numbers
from sklearn.metrics.pairwise import cosine_similarity        # similarity score

# -----------------------------------------------------------------------------
#  Page configuration  (title shown in the browser tab + page layout)
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Movie Recommendation System",
    page_icon="🎬",
    layout="centered",
)

# Build an absolute path to movies.csv that works no matter which folder the
# app is launched from. __file__ is this app.py file; the CSV sits next to it.
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(BASE_DIR, "movies.csv")

# The text columns we will combine into a single feature string per movie.
TEXT_COLUMNS = ["genres", "director", "cast", "keywords", "overview"]


# -----------------------------------------------------------------------------
#  STEP 1 + 2 + 3 + 4 : Load data, engineer features, build the similarity model
#  -----------------------------------------------------------------------------
#  @st.cache_data tells Streamlit to run this function only once and reuse the
#  result. Without it, the (small) model would be rebuilt on every click.
# -----------------------------------------------------------------------------
@st.cache_data
def load_data_and_build_model(csv_path):
    """Read the CSV, build the 'tags' feature, and return (df, similarity_matrix)."""

    # ---- Read the dataset --------------------------------------------------
    df = pd.read_csv(csv_path)

    # ---- Handle missing values safely -------------------------------------
    # If any expected column is missing entirely, create it as empty text.
    # Then replace any empty/NaN cells with "" so string operations never fail.
    for column in TEXT_COLUMNS:
        if column not in df.columns:
            df[column] = ""
        df[column] = df[column].fillna("").astype(str)

    # ---- Feature engineering ----------------------------------------------
    # Combine the chosen text columns into one "tags" string for each movie.
    # Example: "action crime drama christopher nolan christian bale ... gotham"
    # We lowercase everything so "Action" and "action" are treated the same.
    df["tags"] = (
        df["genres"] + " "
        + df["director"] + " "
        + df["cast"] + " "
        + df["keywords"] + " "
        + df["overview"]
    ).str.lower()

    # ---- TF-IDF Vectorization ---------------------------------------------
    # TF-IDF turns each "tags" string into a vector of numbers.
    # Common English words ("the", "a", "is") are ignored via stop_words.
    # Words that are rare across movies but frequent in one movie get a higher
    # weight, so they matter more when comparing similarity.
    tfidf = TfidfVectorizer(stop_words="english")
    tfidf_matrix = tfidf.fit_transform(df["tags"])     # shape: (n_movies, n_words)

    # ---- Cosine Similarity -------------------------------------------------
    # Compare every movie vector with every other movie vector.
    # The result is an n x n matrix where value [i][j] is how similar
    # movie i is to movie j (1.0 = identical direction, 0.0 = nothing in common).
    similarity_matrix = cosine_similarity(tfidf_matrix)

    return df, similarity_matrix


# -----------------------------------------------------------------------------
#  STEP 5 : Recommendation logic
# -----------------------------------------------------------------------------
def recommend(selected_title, df, similarity_matrix, top_n=5):
    """Return the top_n most similar movies to selected_title as a list of dicts."""

    # Find the row index of the movie the user selected.
    movie_index = df.index[df["title"] == selected_title][0]

    # Pair each movie with its similarity score against the selected movie.
    # enumerate gives us (index, score) for every movie.
    scores = list(enumerate(similarity_matrix[movie_index]))

    # Sort movies from most similar to least similar.
    scores = sorted(scores, key=lambda pair: pair[1], reverse=True)

    # Collect the top results, skipping the selected movie itself.
    recommendations = []
    for index, score in scores:
        if index == movie_index:
            continue                      # don't recommend the same movie
        row = df.iloc[index]
        recommendations.append(
            {
                "title": row["title"],
                "genres": row["genres"],
                "overview": row["overview"],
                "score": float(score),    # plain float for clean display
            }
        )
        if len(recommendations) == top_n:
            break

    return recommendations


# -----------------------------------------------------------------------------
#  Sidebar : a short explanation (handy when explaining the project in a viva)
# -----------------------------------------------------------------------------
with st.sidebar:
    st.header("ℹ️ How it works")
    st.markdown(
        """
        This app uses **Content-Based Filtering**:

        1. Combine each movie's *genres, director, cast, keywords* and
           *overview* into one text string.
        2. Convert that text into numbers with **TF-IDF**.
        3. Compare movies using **Cosine Similarity**.
        4. Recommend the 5 most similar movies.

        No internet, API, or database is used — everything runs locally
        from `movies.csv`.
        """
    )


# -----------------------------------------------------------------------------
#  Main UI
# -----------------------------------------------------------------------------
st.title("🎬 Movie Recommendation System")
st.caption("Content-Based Filtering • TF-IDF Vectorization • Cosine Similarity")

# Load the data and build the model. Wrapped in try/except so that, if the CSV
# is ever missing or unreadable, the user sees a clear message instead of a crash.
try:
    movies_df, sim_matrix = load_data_and_build_model(CSV_PATH)
except FileNotFoundError:
    st.error(
        "Could not find 'movies.csv'. Make sure it is in the same folder as app.py."
    )
    st.stop()

st.write(
    f"Pick a movie you like from the **{len(movies_df)}** available titles, "
    "and get 5 similar recommendations."
)

# Dropdown (selectbox) of all movie titles, sorted alphabetically.
movie_titles = sorted(movies_df["title"].tolist())
selected_movie = st.selectbox("🎞️ Choose a movie", movie_titles)

# Recommend button. When clicked, compute and display the recommendations.
if st.button("🔍 Recommend similar movies", type="primary"):
    results = recommend(selected_movie, movies_df, sim_matrix, top_n=5)

    st.subheader(f"Because you liked “{selected_movie}”, you might enjoy:")

    # Show each recommendation in its own bordered card.
    for position, movie in enumerate(results, start=1):
        with st.container(border=True):
            st.markdown(f"### {position}. {movie['title']}")
            st.write(f"**Genres:** {movie['genres']}")

            # Only show the overview if it is not empty (missing-value safe).
            if movie["overview"]:
                st.write(movie["overview"])

            # Show the similarity score as a number and as a progress bar.
            score = movie["score"]
            st.write(f"**Similarity score:** {score:.2f}  ({score * 100:.1f}%)")
            st.progress(float(np.clip(score, 0.0, 1.0)))

    st.success("Done! Pick another movie above to get new recommendations.")
else:
    st.info("Select a movie and click **Recommend similar movies** to begin.")
