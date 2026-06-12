import numpy as np
import pandas as pd

from scipy.sparse import csr_matrix
from sklearn.neighbors import NearestNeighbors


class UserRecommender:

    def __init__(self, refined_dataset):

        self.refined_dataset = refined_dataset

        self.user_to_movie_df = None
        self.user_sparse_matrix = None
        self.knn_model = None

    def train(self):

        self.user_to_movie_df = (
            self.refined_dataset
            .pivot(
                index="user_id",
                columns="movie_title",
                values="rating"
            )
            .fillna(0)
        )

        self.user_sparse_matrix = csr_matrix(
            self.user_to_movie_df.values
        )

        self.knn_model = NearestNeighbors(
            metric="cosine",
            algorithm="brute"
        )

        self.knn_model.fit(
            self.user_sparse_matrix
        )

    def get_similar_users(
            self,
            user_id,
            n=10
    ):

        if user_id not in self.user_to_movie_df.index:
            raise ValueError(
                f"User {user_id} not found"
            )

        row_position = (
            self.user_to_movie_df.index
            .get_loc(user_id)
        )

        knn_input = np.asarray(
            [self.user_to_movie_df.values[row_position]]
        )

        distances, indices = (
            self.knn_model.kneighbors(
                knn_input,
                n_neighbors=n + 1
            )
        )

        similar_users = []

        for idx, dist in zip(
                indices.flatten()[1:],
                distances.flatten()[1:]
        ):

            actual_user_id = (
                self.user_to_movie_df.index[idx]
            )

            similar_users.append({
                "user_id": int(actual_user_id),
                "distance": float(dist)
            })

        return similar_users

    def get_watched_movies(
            self,
            user_id
    ):

        return set(

            self.refined_dataset[
                self.refined_dataset["user_id"]
                == user_id
            ]["movie_title"]

        )

    def recommend_movies(
            self,
            user_id,
            similar_users=15,
            top_n=10
    ):

        neighbors = self.get_similar_users(
            user_id,
            similar_users
        )

        user_ids = [
            x["user_id"]
            for x in neighbors
        ]

        distances = np.array([
            x["distance"]
            for x in neighbors
        ])

        similarities = 1 - distances

        similarity_sum = similarities.sum()

        if similarity_sum == 0:
            similarities = np.ones(
                len(similarities)
            )
            similarity_sum = similarities.sum()

        weights = (
            similarities /
            similarity_sum
        )

        row_positions = [

            self.user_to_movie_df.index.get_loc(
                uid
            )

            for uid in user_ids
        ]

        similar_user_ratings = (
            self.user_to_movie_df.values[
                row_positions
            ]
        )

        weight_matrix = (
            weights[:, np.newaxis]
            + np.zeros(
                len(
                    self.user_to_movie_df.columns
                )
            )
        )

        weighted_matrix = (
            weight_matrix *
            similar_user_ratings
        )

        movie_scores = (
            weighted_matrix.sum(axis=0)
        )

        movies = (
            self.user_to_movie_df.columns
        )

        watched_movies = (
            self.get_watched_movies(
                user_id
            )
        )

        ranked_indices = np.argsort(
            movie_scores
        )[::-1]

        recommendations = []

        for idx in ranked_indices:

            score = float(
                movie_scores[idx]
            )

            if score <= 0:
                continue

            movie_name = movies[idx]

            if movie_name in watched_movies:
                continue

            recommendations.append({
                "movie": movie_name,
                "score": round(score, 4)
            })

            if len(recommendations) >= top_n:
                break

        return recommendations