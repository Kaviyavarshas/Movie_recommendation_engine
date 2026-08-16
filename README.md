# 🎬 Movie Recommendation Engine

A **Machine Learning-based Movie Recommendation Engine** built using **Python, Scikit-learn, Pandas, and Streamlit**.

The application recommends movies that are similar to a user's selected movie based on **user rating patterns**. It uses **K-Nearest Neighbors (KNN)** with **Cosine Similarity** to identify movies with similar rating behavior.

---

## 🚀 Project Overview

The Movie Recommendation Engine allows users to:

* 🔍 Select a movie from the available movie dataset
* 🎥 View detailed information about the selected movie
* ⭐ View the movie's average rating
* 👥 View the total number of ratings
* 🎯 Get similar movie recommendations
* 🖥️ Interact with the recommendation system through a Streamlit web application

The recommendation system uses **Collaborative Filtering**, where movies are recommended based on similarities in how users have rated different movies.

---

## 🧠 Machine Learning Approach

This project uses **Item-Based Collaborative Filtering**.

### Workflow

```text
Movie Dataset
      ↓
Ratings Dataset
      ↓
Data Preprocessing
      ↓
Merge Movies + Ratings
      ↓
Filter Popular Movies
      ↓
Create Movie-User Rating Matrix
      ↓
Convert Matrix to Sparse Matrix
      ↓
KNN Model
      ↓
Cosine Similarity
      ↓
Find Similar Movies
      ↓
Streamlit Web Application
```

---

## 🛠️ Technologies Used

| Technology        | Purpose                         |
| ----------------- | ------------------------------- |
| Python            | Core programming language       |
| Pandas            | Data loading and preprocessing  |
| NumPy             | Numerical operations            |
| Scikit-learn      | Machine Learning                |
| SciPy             | Sparse matrix representation    |
| Streamlit         | Web application                 |
| KNN               | Similarity-based recommendation |
| Cosine Similarity | Measuring movie similarity      |

---

## 📂 Project Structure

```text
Movie-Recommendation-Engine/
│
├── app.py
├── movies.csv
├── ratings.csv
├── requirements.txt
└── README.md
```

### Files Description

**`app.py`**

Contains the complete Streamlit application, including:

* Dataset loading
* Data preprocessing
* Movie filtering
* User-movie matrix creation
* Sparse matrix conversion
* KNN model training
* Movie recommendation logic
* Streamlit UI

**`movies.csv`**

Contains movie information such as:

* `movieId`
* `title`
* `genres`

**`ratings.csv`**

Contains user movie ratings such as:

* `userId`
* `movieId`
* `rating`
* `timestamp`

---

## 📊 Dataset Processing

The application loads the movie and rating datasets and combines them using the `movieId` column.

```python
movie_data = pd.merge(
    ratings,
    movies,
    on='movieId'
)
```

To improve the quality of recommendations, movies with fewer than **20 ratings** are removed.

```python
movie_rating_count = (
    movie_data.groupby('title')['rating']
    .count()
    .reset_index(name='num_ratings')
)
```

This helps reduce recommendations based on movies with very limited rating information.

---

## 🔢 Movie-User Matrix

A movie-user rating matrix is created using Pandas.

```python
movie_user_matrix = movie_data.pivot_table(
    index='title',
    columns='userId',
    values='rating'
).fillna(0)
```

The matrix represents:

```text
              User 1   User 2   User 3   User 4
Movie A          5        0        4        0
Movie B          4        0        5        0
Movie C          0        3        0        5
```

Missing ratings are replaced with `0`.

---

## ⚡ Sparse Matrix

The movie-user matrix can contain a large number of zero values.

Therefore, the matrix is converted into a **Compressed Sparse Row (CSR) matrix**.

```python
movie_sparse_matrix = csr_matrix(
    movie_user_matrix.values
)
```

This provides a more efficient representation for similarity calculations.

---

## 🤖 KNN Recommendation Model

The recommendation engine uses Scikit-learn's `NearestNeighbors` algorithm.

```python
model = NearestNeighbors(
    metric='cosine',
    algorithm='brute',
    n_neighbors=6
)
```

### Why KNN?

KNN identifies movies that are closest to the selected movie based on their rating patterns.

### Why Cosine Similarity?

Cosine similarity measures how similar two movies are based on the direction of their rating vectors rather than their absolute magnitude.

The model finds the **5 nearest movies** because one of the 6 neighbors returned is the selected movie itself.

---

## 🎯 Recommendation Process

When a user selects a movie:

1. The application checks whether the movie exists in the movie-user matrix.
2. The selected movie's index is identified.
3. The movie's rating vector is passed to the KNN model.
4. KNN calculates distances to other movies using cosine distance.
5. The closest movies are identified.
6. The selected movie itself is excluded.
7. The remaining movies are displayed as recommendations.

```python
distances, suggestions = model.kneighbors(
    movie_user_matrix.iloc[movie_index, :]
    .values
    .reshape(1, -1)
)
```

---

## 🎥 Movie Details

For the selected movie, the application displays:

* Movie title
* Movie ID
* Genres
* Average rating
* Total number of ratings

Example:

```text
🎥 Movie Details

Movie: Toy Story (1995)
Movie ID: 1
Genres: Adventure|Animation|Children|Comedy|Fantasy
Average Rating: 3.92
Total Ratings: 49695
```

---

## ⭐ Recommendations

The system displays similar movies based on the learned rating patterns.

Example:

```text
⭐ Recommended Movies

1. Toy Story 2 (1999)
2. Bug's Life, A (1998)
3. Monsters, Inc. (2001)
4. Finding Nemo (2003)
5. Shrek (2001)
```

The actual recommendations depend on the dataset and selected movie.

---

## 🖥️ Streamlit Interface

The application provides a simple interactive interface where users can select their favorite movie and generate recommendations.

### Main Features

* 🎬 Movie Recommendation Engine
* 🔍 Movie selection
* 🎥 Movie details
* ⭐ Average rating
* 📊 Rating count
* 🎯 Similar movie recommendations
* 🌙 Custom dark-themed interface

---

## ⚙️ Installation

### 1. Clone the Repository

```bash
git clone https://github.com/your-username/movie-recommendation-engine.git
```

### 2. Navigate to the Project Directory

```bash
cd movie-recommendation-engine
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

### 4. Activate the Virtual Environment

#### Windows

```bash
venv\Scripts\activate
```

#### macOS / Linux

```bash
source venv/bin/activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## 📦 Requirements

Create a `requirements.txt` file containing:

```text
streamlit
pandas
scipy
scikit-learn
```

---

## ▶️ Run the Application

Run the following command from the project directory:

```bash
streamlit run app.py
```

The application will open in your browser.

---

## 📁 Dataset

This project requires two CSV files:

### `movies.csv`

Expected columns:

```text
movieId
title
genres
```

### `ratings.csv`

Expected columns:

```text
userId
movieId
rating
timestamp
```

The application currently loads up to **500,000 ratings** from `ratings.csv`:

```python
ratings = pd.read_csv(
    "ratings.csv",
    nrows=500000
)
```

Make sure both CSV files are placed in the same directory as `app.py`.

---

## 🔍 Example Usage

### Step 1

Start the Streamlit application.

```bash
streamlit run app.py
```

### Step 2

Select a movie from:

```text
🔍 Search Your Favorite Movie
```

### Step 3

Click:

```text
Recommend Movies
```

### Step 4

The application displays:

```text
🎥 Movie Details
```

followed by:

```text
⭐ Recommended Movies
```

---

## 💡 Key Machine Learning Concepts

This project demonstrates practical implementation of:

* Collaborative Filtering
* K-Nearest Neighbors
* Cosine Similarity
* User-Movie Matrix
* Sparse Matrix Representation
* Similarity-Based Recommendation
* Data Preprocessing
* Feature Representation
* Streamlit Model Deployment

---

## 🔮 Future Improvements

The recommendation engine can be enhanced with:

* 🎞️ Movie posters using an external movie API
* ⭐ Personalized recommendations based on individual users
* 🧠 Hybrid recommendation using content + collaborative filtering
* 🔎 Movie search functionality
* 📈 Recommendation confidence/similarity scores
* 🗄️ Database integration
* 🚀 Cloud deployment
* 👤 User login and personalized profiles
* 🧠 Deep Learning-based recommendation models

---

## 📌 Project Highlights

* Built an end-to-end **Machine Learning recommendation system**
* Implemented **Item-Based Collaborative Filtering**
* Used **KNN with Cosine Distance** for finding similar movies
* Applied **CSR sparse matrix** representation
* Developed an interactive **Streamlit web application**
* Added movie information and rating statistics
* Implemented dataset filtering to focus on movies with sufficient ratings

---

## 👩‍💻 Author

**Kaviyavarsha S**

AI / ML Engineer | Generative AI Enthusiast

### Skills Demonstrated

`Python` `Machine Learning` `Pandas` `Scikit-learn` `SciPy` `Collaborative Filtering` `KNN` `Cosine Similarity` `Streamlit`

---
