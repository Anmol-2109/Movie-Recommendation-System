import numpy as np

from scipy.sparse import csr_matrix
from sklearn.neighbors import NearestNeighbors


class MovieRecommender:

    def __init__(self, refined_dataset):

        self.refined_dataset = refined_dataset

        self.movie_to_user_df = None
        self.movie_sparse_matrix = None

        self.knn_model = None

        self.movies_list = None
        self.movie_dict = None
        self.case_insensitive_movies = None

    def train(self):

        self.movie_to_user_df = (

            self.refined_dataset
            .pivot(
                index="movie_title",
                columns="user_id",
                values="rating"
            )
            .fillna(0)

        )

        self.movie_sparse_matrix = csr_matrix(
            self.movie_to_user_df.values
        )

        self.knn_model = NearestNeighbors(
            metric="cosine",
            algorithm="brute"
        )

        self.knn_model.fit(
            self.movie_sparse_matrix
        )

        self.movies_list = list(
            self.movie_to_user_df.index
        )

        self.movie_dict = {

            movie: index

            for index, movie
            in enumerate(self.movies_list)

        }

        self.case_insensitive_movies = [

            movie.lower()

            for movie
            in self.movies_list

        ]

    def recommend_similar_movies(
            self,
            movie_name,
            top_n=10
    ):

        if movie_name not in self.movie_dict:

            raise ValueError(
                f"Movie not found: {movie_name}"
            )

        movie_index = (
            self.movie_dict[movie_name]
        )

        knn_input = np.asarray(
            [
                self.movie_to_user_df.values[
                    movie_index
                ]
            ]
        )

        top_n = min(
            len(self.movies_list) - 1,
            top_n
        )

        distances, indices = (

            self.knn_model.kneighbors(
                knn_input,
                n_neighbors=top_n + 1
            )

        )

        recommendations = []

        for distance, index in zip(
                distances.flatten()[1:],
                indices.flatten()[1:]
        ):

            recommendations.append({

                "movie":
                    self.movies_list[index],

                "similarity":
                    round(
                        1 - float(distance),
                        4
                    )

            })

        return recommendations

    def get_movie_suggestions(
            self,
            partial_movie_name
    ):

        partial_movie_name = (
            partial_movie_name.lower()
        )

        temp = ""

        possible_movies = (
            self.case_insensitive_movies.copy()
        )

        for character in partial_movie_name:

            temp += character

            filtered = []

            for movie in possible_movies:

                if temp in movie:
                    filtered.append(movie)

            if len(filtered) == 0:
                break

            filtered.sort()

            possible_movies = filtered.copy()

        suggestions = []

        for movie in possible_movies[:15]:

            index = (
                self.case_insensitive_movies
                .index(movie)
            )

            suggestions.append(
                self.movies_list[index]
            )

        return suggestions

    def search_movie(
            self,
            movie_name
    ):

        movie_name_lower = (
            movie_name.lower()
        )

        if movie_name_lower in (
                self.case_insensitive_movies
        ):

            index = (
                self.case_insensitive_movies
                .index(movie_name_lower)
            )

            return {
                "found": True,
                "movie":
                    self.movies_list[index]
            }

        return {
            "found": False,
            "suggestions":
                self.get_movie_suggestions(
                    movie_name
                )
        }