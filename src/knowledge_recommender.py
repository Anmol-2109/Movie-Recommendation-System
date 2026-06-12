import pandas as pd


class KnowledgeRecommender:

    def __init__(self, merged_dataset, movies_dataset):

        self.merged_dataset = merged_dataset
        self.movies_dataset = movies_dataset

    def get_top_rated_movies(self, top_n=10):

        result = (
            self.merged_dataset
            .groupby("movie_title")["rating"]
            .mean()
            .sort_values(ascending=False)
            .head(top_n)
            .reset_index(name="avg_rating")
        )

        return result

    def get_popular_movies(self, min_viewers=400):

        result = (
            self.merged_dataset
            .groupby("movie_title")["rating"]
            .count()
            .reset_index(name="num_viewers")
        )

        result = result[
            result["num_viewers"] >= min_viewers
        ]

        return result.sort_values(
            "num_viewers",
            ascending=False
        )

    def get_top_rated_popular_movies(
            self,
            min_rating=4.0,
            min_viewers=300
    ):

        avg_rating = (
            self.merged_dataset
            .groupby("movie_title")["rating"]
            .mean()
            .reset_index(name="avg_rating")
        )

        popularity = (
            self.merged_dataset
            .groupby("movie_title")["rating"]
            .count()
            .reset_index(name="num_viewers")
        )

        merged = pd.merge(
            avg_rating,
            popularity,
            on="movie_title"
        )

        return merged[
            (merged["avg_rating"] >= min_rating)
            &
            (merged["num_viewers"] >= min_viewers)
        ].sort_values(
            ["avg_rating", "num_viewers"],
            ascending=False
        )

    def get_movies_by_genre(
            self,
            genre,
            min_rating=4.0,
            min_viewers=100
    ):

        genre_movies = self.movies_dataset[
            self.movies_dataset[genre] == 1
        ][["movie_id", "movie_title"]]

        merged = pd.merge(
            self.merged_dataset,
            genre_movies,
            on=["movie_id", "movie_title"],
            how="inner"
        )

        ratings = (
            merged
            .groupby("movie_title")["rating"]
            .mean()
            .reset_index(name="avg_rating")
        )

        viewers = (
            merged
            .groupby("movie_title")["rating"]
            .count()
            .reset_index(name="num_viewers")
        )

        final = pd.merge(
            ratings,
            viewers,
            on="movie_title"
        )

        return final[
            (final["avg_rating"] >= min_rating)
            &
            (final["num_viewers"] >= min_viewers)
        ].sort_values(
            ["avg_rating", "num_viewers"],
            ascending=False
        )