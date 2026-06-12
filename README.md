# 🎬 Movie Recommendation System

A Machine Learning based Movie Recommendation System that generates personalized movie suggestions using Collaborative Filtering and Matrix Factorization techniques.

The project implements multiple recommendation algorithms including:

* User-Based Collaborative Filtering (KNN)
* Item-Based Collaborative Filtering (KNN)
* Matrix Factorization using Singular Value Decomposition (SVD)
* Movie Search & Recommendation Engine
* Similar User Discovery
* Similar Movie Recommendation

Built using Python, Pandas, NumPy, SciPy, and Scikit-Learn.

---

# 🚀 Features

## 1. User-Based Recommendations

Recommend movies to a user based on preferences of similar users.

How it works:

* Finds users with similar rating patterns using K-Nearest Neighbors.
* Calculates similarity scores.
* Generates weighted recommendations from neighbors.
* Filters movies already watched by the target user.

Example:

```text
User ID: 50

Recommended Movies:

The Shawshank Redemption
Star Wars
Toy Story
Pulp Fiction
```

---

## 2. Similar Movie Recommendation

Recommend movies similar to a given movie.

How it works:

* Builds a movie-user rating matrix.
* Applies cosine similarity using KNN.
* Finds nearest neighboring movies.

Example:

```text
Input Movie:
Toy Story

Output:

Aladdin
Lion King
Beauty and the Beast
```

---

## 3. Matrix Factorization (SVD)

Discover latent movie relationships using Singular Value Decomposition.

How it works:

* Builds utility matrix.
* Handles missing ratings.
* Normalizes data.
* Performs SVD decomposition.
* Uses latent features to generate recommendations.

Benefits:

* Better generalization.
* Captures hidden movie relationships.
* Reduces dimensionality.

---

## 4. Movie Search

Supports movie lookup with:

* Case-insensitive search
* Partial movie matching
* Movie suggestions when exact title is not found

Example:

```text
Input:
star

Suggestions:
Star Wars
Star Trek
```

---

# 🏗 System Architecture

```text
                    +----------------+
                    | MovieLens Data |
                    +--------+-------+
                             |
                             v
                   +------------------+
                   |   Data Loader     |
                   +------------------+
                             |
                             v
                 +----------------------+
                 | Dataset Processing   |
                 +----------------------+
                             |
      ------------------------------------------------
      |                      |                       |
      v                      v                       v

+---------------+   +----------------+   +----------------+
| User KNN      |   | Movie KNN      |   | SVD Engine     |
| Recommender   |   | Recommender    |   | Matrix Factor  |
+---------------+   +----------------+   +----------------+
      |                      |                       |
      ------------------------------------------------
                             |
                             v
                  +----------------------+
                  | Recommendation Layer |
                  +----------------------+
                             |
                             v
                    +----------------+
                    | CLI Interface  |
                    +----------------+
```

---

# 📂 Project Structure

```text
Movie-Recommendation-System
│
├── data/
│   ├── u.data
│   └── u.item
│
├── src/
│   ├── data_loader.py
│   ├── recommender_service.py
│   ├── user_recommender.py
│   ├── movie_recommender.py
│   ├── svd_recommender.py
│   └── knowledge_recommender.py
│
├── main.py
├── requirements.txt
└── README.md
```

---

# 🧠 Recommendation Algorithms

## User-Based Collaborative Filtering

Uses:

```python
NearestNeighbors(
    metric="cosine",
    algorithm="brute"
)
```

Workflow:

1. Create User-Movie Matrix
2. Find Similar Users
3. Calculate Similarity Weights
4. Aggregate Ratings
5. Generate Recommendations

---

## Item-Based Collaborative Filtering

Uses:

```python
NearestNeighbors(
    metric="cosine",
    algorithm="brute"
)
```

Workflow:

1. Create Movie-User Matrix
2. Compute Movie Similarities
3. Find Nearest Neighbor Movies
4. Return Similar Recommendations

---

## Matrix Factorization (SVD)

Workflow:

1. Create Utility Matrix
2. Handle Missing Ratings
3. Mean Centering
4. Apply SVD

```python
U, S, V = np.linalg.svd(matrix)
```

5. Extract Latent Features
6. Compute Similar Movies

---

# 📊 Dataset

Dataset Used:

MovieLens 100K

Statistics:

* 100,000 Ratings
* 943 Users
* 1,682 Movies

Rating Scale:

```text
1 → Strong Dislike
2 → Dislike
3 → Neutral
4 → Like
5 → Strong Like
```

---

# ⚙️ Installation

## Step 1

Clone repository

```bash
git clone https://github.com/yourusername/movie-recommendation-system.git
```

## Step 2

Move into project directory

```bash
cd movie-recommendation-system
```

## Step 3

Install dependencies

```bash
pip install -r requirements.txt
```

Required libraries include Pandas, NumPy, SciPy, Scikit-Learn, and Matplotlib.

---

# 📥 Download Dataset

Download MovieLens 100K Dataset:

https://grouplens.org/datasets/movielens/

Extract files and place:

```text
data/
├── u.data
└── u.item
```

---

# ▶️ Running the Project

Run:

```bash
python main.py
```

Menu:

```text
==================================================
MOVIE RECOMMENDATION SYSTEM
==================================================

1. User Recommendations
2. Similar Movies
3. Search Movie
4. Similar Movies (SVD)
5. Exit
```

---

# Example Usage

## User Recommendation

```text
Enter choice: 1

User ID: 50

Number of Similar Users: 10

Number of Movies: 5
```

Output:

```text
Recommendations:

Star Wars
Titanic
Toy Story
Jurassic Park
Fargo
```

---

## Similar Movie Recommendation

```text
Enter choice: 2

Movie Name:
Toy Story
```

Output:

```text
Aladdin
Lion King
Beauty and the Beast
```

---

# 📈 Machine Learning Concepts Covered

### Recommendation Systems

* Collaborative Filtering
* User-Based Filtering
* Item-Based Filtering
* Matrix Factorization

### Similarity Measures

* Cosine Similarity
* Nearest Neighbor Search

### Linear Algebra

* Matrix Operations
* Singular Value Decomposition

### Data Processing

* Sparse Matrices
* Utility Matrix Construction
* Missing Value Handling

### Machine Learning

* K-Nearest Neighbors
* Dimensionality Reduction
* Recommendation Ranking

---

# 🎯 Future Improvements

* Hybrid Recommendation System
* Content-Based Filtering
* Deep Learning Recommenders
* Neural Collaborative Filtering
* REST API using FastAPI
* Web Interface using React
* Docker Deployment
* Real-Time Recommendation Engine
* Model Persistence using Joblib

---

# 💡 Key Learning Outcomes

This project demonstrates:

* Recommendation System Design
* Machine Learning Pipeline Development
* Collaborative Filtering Algorithms
* Matrix Factorization Techniques
* Data Engineering Fundamentals
* Software Design using Modular Architecture
* Object-Oriented Programming
* Scalable Service-Based Design

---

# 👨‍💻 Author

Developed as a Machine Learning and Recommendation Systems project to explore real-world recommender architectures used by Netflix, Amazon, YouTube, and Spotify.
