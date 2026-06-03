# 🎬 Movie Recommendation System using Machine Learning

A simple, fully working **Content-Based Movie Recommendation System** built as a
college ML mini-project. You pick a movie you like, and the app recommends **5
similar movies** along with their **similarity scores**.

Everything runs **locally** on your laptop — there is **no API, no API key, no
internet, and no database** required. The only data file is the included
`movies.csv`.

---

## 🧠 Machine Learning Technique Used

This project uses **Content-Based Filtering**, powered by two classic ML/NLP ideas:

| Concept | What it does here |
|---|---|
| **TF-IDF Vectorization** | Converts each movie's text (genres, cast, etc.) into numbers |
| **Cosine Similarity** | Measures how "close" two movies are based on those numbers |

> **Content-based filtering** recommends items that are *similar in content* to
> something the user already likes. Here, two movies are "similar" if their
> genres, director, cast, keywords, and plot description use similar words.

---

## 📂 Project Structure

```
Movie-Recommendation-System/
│
├── app.py            # The Streamlit application (all the logic + UI)
├── requirements.txt  # The Python libraries needed
├── movies.csv        # The dataset (62 movies) — already included
└── README.md         # This file
```

---

## ⚙️ How to Run (Windows)

Open **Command Prompt / PowerShell** inside the project folder and run:

```bat
py -m pip install -r requirements.txt
py -m streamlit run app.py
```

A browser tab will open automatically at `http://localhost:8501`.

> On **macOS / Linux**, use `python3` instead of `py`:
> ```bash
> python3 -m pip install -r requirements.txt
> python3 -m streamlit run app.py
> ```

**Tested with:** Python 3.12, pandas 3.0, numpy 2.4, scikit-learn 1.8,
streamlit 1.58. (The `requirements.txt` uses minimum versions, so a slightly
older or newer set will also work.)

---

## 🖥️ What the App Does

1. Shows a **dropdown** with all 62 movie titles.
2. You pick a movie and click **"Recommend similar movies"**.
3. The app shows the **top 5 most similar movies**, each with:
   - its genres,
   - a one-line overview,
   - a **similarity score** (0.00 – 1.00) shown as a number *and* a progress bar.

---

## 🔬 How It Works (Step by Step)

This is the part most useful to understand for a **viva**. The whole pipeline
lives in `app.py`.

### 1. Dataset Preparation
The dataset `movies.csv` has 62 popular movies. Each row contains:

| Column | Example |
|---|---|
| `movie_id` | `1` |
| `title` | `The Dark Knight` |
| `genres` | `Action Crime Drama Thriller` |
| `director` | `Christopher Nolan` |
| `cast` | `Christian Bale, Heath Ledger, Aaron Eckhart` |
| `keywords` | `batman superhero vigilante joker gotham` |
| `overview` | `A masked vigilante faces a chaotic criminal mastermind...` |

**Missing values are handled safely**: the code replaces any empty/NaN cell with
an empty string (`""`) before processing. (The movie *Skyfall* deliberately has
an empty `keywords` field to show this works without crashing.)

### 2. Feature Engineering
A recommendation model cannot read raw columns directly, so we combine the useful
text columns into a single string per movie called **`tags`**:

```
tags = genres + director + cast + keywords + overview   (all lowercased)
```

Example for *The Dark Knight*:
```
action crime drama thriller christopher nolan christian bale, heath ledger,
aaron eckhart batman superhero vigilante joker gotham a masked vigilante ...
```

Now every movie is represented by **one block of descriptive text**.

### 3. TF-IDF Vectorization
We use scikit-learn's `TfidfVectorizer` to turn each `tags` string into a vector
of numbers. **TF-IDF** stands for **Term Frequency – Inverse Document Frequency**:

- **TF (Term Frequency):** how often a word appears in *this* movie's tags.
- **IDF (Inverse Document Frequency):** how *rare* that word is across *all*
  movies. Rare-but-meaningful words (like `gotham` or `pixar`) get a **higher
  weight**; very common words get a lower weight.
- Common English words (`the`, `is`, `a`, …) are removed using
  `stop_words="english"`.

The result is a matrix of shape `(number_of_movies × number_of_words)`, where each
movie is a numeric vector.

### 4. Cosine Similarity
To compare two movie vectors, we use **cosine similarity**, which measures the
**angle** between them (not their length):

- Score **1.0** → the two movies point in the same direction (very similar).
- Score **0.0** → no words in common (not similar).

We compute this for **every pair of movies**, producing a
`(movies × movies)` similarity matrix. Cell `[i][j]` tells us how similar
movie `i` is to movie `j`.

> **Why cosine and not plain distance?** Cosine similarity ignores how *long* the
> text is and focuses on *what words* are shared — perfect for comparing
> documents of different lengths.

### 5. Recommendation Workflow
When you select a movie:

1. Find that movie's row in the similarity matrix.
2. Read its similarity score against every other movie.
3. Sort those scores from highest to lowest.
4. Skip the movie itself (it's always a perfect match with itself).
5. Return the **top 5** movies with the highest scores.

That's the complete recommendation pipeline:

```
movies.csv  ->  combine into "tags"  ->  TF-IDF vectors
            ->  cosine similarity matrix  ->  sort  ->  top 5 recommendations
```

---

## 🧪 Example

Picking **"The Dark Knight"** returns other Christopher Nolan / Batman films
such as *The Dark Knight Rises*, *Batman Begins*, and *The Prestige*, because
they share many of the same words (director, genre, themes).

Picking **"Toy Story"** returns other Pixar/animation films like *Up*,
*The Incredibles*, *Coco*, and *Inside Out*.

---

## 📚 Libraries Used

- **pandas** – read and clean the CSV dataset
- **numpy** – small numeric helper for the similarity score
- **scikit-learn** – `TfidfVectorizer` and `cosine_similarity`
- **streamlit** – the interactive web user interface

---

## ❓ Likely Viva Questions (quick answers)

- **What type of recommender is this?** Content-based filtering.
- **Why TF-IDF over simple word counts?** It down-weights common words and
  up-weights rare, meaningful ones, giving better similarity quality.
- **Why cosine similarity?** It compares text by shared words regardless of
  document length.
- **Does it use ratings or other users' behavior?** No — that would be
  *collaborative filtering*. This system only uses each movie's own content.
- **What is a limitation?** It can only recommend based on text we have; it can't
  capture personal taste or popularity, and a new movie with no description
  can't be matched well ("cold start").
