from src.user_recommender import UserRecommender
from src.movie_recommender import MovieRecommender
from src.svd_recommender import (
    SVDRecommender
)


class RecommenderService:

    def __init__(self, refined_dataset):

        self.user_recommender = (
            UserRecommender(
                refined_dataset
            )
        )

        self.movie_recommender = (
            MovieRecommender(
                refined_dataset
            )
        )

        self.svd_recommender = (
            SVDRecommender(
                refined_dataset
            )
        )

    def initialize(self):

        print(
            "Training User KNN..."
        )

        self.user_recommender.train()

        print(
            "Training Movie KNN..."
        )

        self.movie_recommender.train()

        print(
            "Models Ready."
        )

        print("Training SVD...")

        self.svd_recommender.train()