# ==========================================================
# MOVIE RECOMMENDATION ENGINE
# ==========================================================

# =========================
# IMPORT LIBRARIES
# =========================

import streamlit as st
import pandas as pd

from scipy.sparse import csr_matrix
from sklearn.neighbors import NearestNeighbors


# ==========================================================
# PAGE CONFIGURATION
# ==========================================================

st.set_page_config(
    page_title="MOVIE RECOMMENDATION ENGINE",
    page_icon="🎬",
    layout="wide"
)


# ==========================================================
# CUSTOM CSS STYLING
# ==========================================================

st.markdown("""
<style>

.main {
    background-color: #0F172A;
}

h1 {
    color: #FACC15;
    text-align: center;
    font-size: 45px;
}

h2 {
    color: #38BDF8;
}

.movie-card {
    background-color: #1E293B;
    padding: 20px;
    border-radius: 15px;
    margin-bottom: 15px;
    color: white;
    box-shadow: 0px 4px 10px rgba(0,0,0,0.3);
}

.stButton>button {
    background-color: #FACC15;
    color: black;
    border-radius: 10px;
    height: 3em;
    width: 100%;
    font-size: 18px;
    font-weight: bold;
}

</style>
""", unsafe_allow_html=True)


# ==========================================================
# APPLICATION TITLE
# ==========================================================

st.title("🎬 MOVIE RECOMMENDATION ENGINE")


# ==========================================================
# LOAD DATASETS
# ==========================================================

@st.cache_data
def load_data():

    movies = pd.read_csv("movies.csv")

    ratings = pd.read_csv(
        "ratings.csv",
        nrows=500000
    )

    movie_data = pd.merge(
        ratings,
        movies,
        on='movieId'
    )

    return movie_data


movie_data = load_data()


# ==========================================================
# FILTER POPULAR MOVIES
# ==========================================================

movie_rating_count = (
    movie_data.groupby('title')['rating']
    .count()
    .reset_index(name='num_ratings')
)

popular_movies = movie_rating_count[
    movie_rating_count['num_ratings'] >= 20
]

movie_data = movie_data[
    movie_data['title'].isin(
        popular_movies['title']
    )
]


# ==========================================================
# CREATE USER-MOVIE MATRIX
# ==========================================================

movie_user_matrix = movie_data.pivot_table(
    index='title',
    columns='userId',
    values='rating'
).fillna(0)


# ==========================================================
# CONVERT TO SPARSE MATRIX
# ==========================================================

movie_sparse_matrix = csr_matrix(
    movie_user_matrix.values
)


# ==========================================================
# TRAIN KNN MODEL
# ==========================================================

model = NearestNeighbors(
    metric='cosine',
    algorithm='brute',
    n_neighbors=6
)

model.fit(movie_sparse_matrix)


# ==========================================================
# MOVIE RECOMMENDATION FUNCTION
# ==========================================================

def recommend_movies(movie_name):

    if movie_name not in movie_user_matrix.index:
        return None

    movie_index = movie_user_matrix.index.get_loc(
        movie_name
    )

    distances, suggestions = model.kneighbors(
        movie_user_matrix.iloc[movie_index, :]
        .values
        .reshape(1, -1)
    )

    recommended_movies = []

    for i in range(1, len(suggestions.flatten())):

        recommended_movie = movie_user_matrix.index[
            suggestions.flatten()[i]
        ]

        recommended_movies.append(
            recommended_movie
        )

    return recommended_movies


# ==========================================================
# SEARCH BAR
# ==========================================================

st.markdown("## 🔍 Search Your Favorite Movie")

movie_list = movie_user_matrix.index.tolist()

selected_movie = st.selectbox(
    "Select Movie",
    movie_list
)


# ==========================================================
# RECOMMEND BUTTON
# ==========================================================

if st.button("Recommend Movies"):


    # ======================================================
    # MOVIE DETAILS
    # ======================================================

    movie_info = movie_data[
        movie_data['title'] == selected_movie
    ]


    st.markdown("## 🎥 Movie Details")


    st.markdown(f"""
    <div class="movie-card">

    <h3>{selected_movie}</h3>

    <p><b>Movie ID:</b>
    {movie_info.iloc[0]['movieId']}</p>

    <p><b>Genres:</b>
    {movie_info.iloc[0]['genres']}</p>

    <p><b>Average Rating:</b>
    {movie_info['rating'].mean():.2f}</p>

    <p><b>Total Ratings:</b>
    {movie_info['rating'].count()}</p>

    </div>
    """, unsafe_allow_html=True)


    # ======================================================
    # RECOMMENDED MOVIES
    # ======================================================

    recommendations = recommend_movies(
        selected_movie
    )

    st.markdown("## ⭐ Recommended Movies")


    for movie in recommendations:

        rec_data = movie_data[
            movie_data['title'] == movie
        ]


        st.markdown(f"""
        <div class="movie-card">

        <h3>{movie}</h3>

        <p><b>Movie ID:</b>
        {rec_data.iloc[0]['movieId']}</p>

        <p><b>Genres:</b>
        {rec_data.iloc[0]['genres']}</p>

        <p><b>Average Rating:</b>
        {rec_data['rating'].mean():.2f}</p>

        </div>
        """, unsafe_allow_html=True)


        