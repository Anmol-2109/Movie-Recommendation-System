import pandas as pd


class DataLoader:

    @staticmethod
    def load_ratings(data_path):
        columns = ["user_id", "movie_id", "rating", "timestamp"]

        return pd.read_csv(
            data_path,
            sep="\t",
            names=columns,
            header=None
        )

    @staticmethod
    def load_movies(movie_path):

        columns = [
            "movie_id",
            "movie_title",
            "release_date",
            "video_release_date",
            "imdb_url",
            "unknown",
            "Action",
            "Adventure",
            "Animation",
            "Children",
            "Comedy",
            "Crime",
            "Documentary",
            "Drama",
            "Fantasy",
            "Film-Noir",
            "Horror",
            "Musical",
            "Mystery",
            "Romance",
            "Sci-Fi",
            "Thriller",
            "War",
            "Western"
        ]

        return pd.read_csv(
            movie_path,
            sep="|",
            names=columns,
            encoding="latin-1",
            header=None
        )

    @staticmethod
    def load_merged_dataset(ratings_path, movies_path):

        ratings = DataLoader.load_ratings(ratings_path)
        movies = DataLoader.load_movies(movies_path)

        movie_dataset = movies[["movie_id", "movie_title"]]

        merged = pd.merge(
            ratings,
            movie_dataset,
            on="movie_id",
            how="inner"
        )

        return merged, movies
    
    @staticmethod
    def load_refined_dataset(
        ratings_path,
        movies_path
    ):

        merged_dataset, movies_dataset = (
            DataLoader.load_merged_dataset(
            ratings_path,
            movies_path
           )
        )

        refined_dataset = (
        merged_dataset
        .groupby(
            ["user_id", "movie_title"],
            as_index=False
        )
        .agg({
            "rating": "mean"
        })
        )

        return (
        merged_dataset,
        refined_dataset,
        movies_dataset
        )