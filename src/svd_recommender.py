import numpy as np


class SVDRecommender:

    def __init__(self, refined_dataset):

        self.refined_dataset = refined_dataset

        self.unique_users = None
        self.unique_movies = None

        self.movies_dict = None

        self.utility_matrix = None

        self.U = None
        self.S = None
        self.V = None

        self.case_insensitive_movies = None

    def train(self):

        self.unique_users = (
            self.refined_dataset["user_id"]
            .unique()
        )

        self.unique_movies = (
            self.refined_dataset["movie_title"]
            .unique()
        )

        self.movies_dict = {

            movie: idx

            for idx, movie
            in enumerate(
                self.unique_movies
            )
        }

        users_list = (
            self.refined_dataset[
                "user_id"
            ].tolist()
        )

        movie_list = (
            self.refined_dataset[
                "movie_title"
            ].tolist()
        )

        ratings_list = (
            self.refined_dataset[
                "rating"
            ].tolist()
        )

        self.utility_matrix = np.asarray(
            [
                [
                    np.nan
                    for _ in range(
                        len(
                            self.unique_users
                        )
                    )
                ]
                for _ in range(
                    len(
                        self.unique_movies
                    )
                )
            ]
        )

        for i in range(
                len(ratings_list)
        ):

            movie_idx = (
                self.movies_dict[
                    movie_list[i]
                ]
            )

            user_idx = (
                users_list[i] - 1
            )

            self.utility_matrix[
                movie_idx
            ][user_idx] = (
                ratings_list[i]
            )

        mask = np.isnan(
            self.utility_matrix
        )

        masked_arr = np.ma.masked_array(
            self.utility_matrix,
            mask
        )

        temp_mask = masked_arr.T

        rating_means = np.mean(
            temp_mask,
            axis=0
        )

        filled_matrix = (
            temp_mask.filled(
                rating_means
            )
        )

        filled_matrix = (
            filled_matrix.T
        )

        filled_matrix = (
            filled_matrix
            -
            rating_means.data[
                :,
                np.newaxis
            ]
        )

        filled_matrix = (
            filled_matrix.T
            /
            np.sqrt(
                len(
                    self.movies_dict
                ) - 1
            )
        )

        self.U, self.S, self.V = (
            np.linalg.svd(
                filled_matrix
            )
        )

        self.case_insensitive_movies = [

            movie.lower()

            for movie
            in self.unique_movies

        ]

    def top_cosine_similarity(
            self,
            data,
            movie_id,
            top_n=10
    ):

        movie_row = data[
            movie_id,
            :
        ]

        magnitude = np.sqrt(
            np.einsum(
                "ij,ij->i",
                data,
                data
            )
        )

        similarity = (

            np.dot(
                movie_row,
                data.T
            )

            /

            (
                magnitude[
                    movie_id
                ]
                *
                magnitude
            )

        )

        sort_indexes = np.argsort(
            -similarity
        )

        return sort_indexes[
               :top_n
               ]

    def recommend_similar_movies(
            self,
            movie_name,
            top_n=10,
            k=50
    ):

        if movie_name not in (
                self.movies_dict
        ):
            raise ValueError(
                "Movie not found"
            )

        sliced = (
            self.V.T[:, :k]
        )

        movie_id = (
            self.movies_dict[
                movie_name
            ]
        )

        indexes = (
            self.top_cosine_similarity(
                sliced,
                movie_id,
                top_n
            )
        )

        recommendations = []

        for idx in indexes[1:]:

            recommendations.append(
                self.unique_movies[
                    idx
                ]
            )

        return recommendations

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

            idx = (
                self.case_insensitive_movies
                .index(
                    movie_name_lower
                )
            )

            return {
                "found": True,
                "movie":
                    self.unique_movies[
                        idx
                    ]
            }

        return {
            "found": False
        }