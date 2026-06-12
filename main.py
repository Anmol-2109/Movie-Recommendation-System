from src.data_loader import DataLoader
from src.recommender_service import (
    RecommenderService
)


def main():

    merged_dataset, refined_dataset, movies = (

        DataLoader.load_refined_dataset(
            "data/u.data",
            "data/u.item"
        )

    )

    service = RecommenderService(
        refined_dataset
    )

    service.initialize()

    while True:

        print("\n")
        print("=" * 50)
        print("MOVIE RECOMMENDATION SYSTEM")
        print("=" * 50)

        print("1. User Recommendations")
        print("2. Similar Movies")
        print("3. Search Movie")
        print("4. Similar Movies (SVD)")
        print("5. Exit")

        choice = input(
            "\nEnter choice: "
        )

        if choice == "1":

            user_id = int(
                input("User ID: ")
            )

            similar_users = int(
                input(
                    "Number of Similar Users: "
                )
            )

            top_n = int(
                input(
                    "Number of Movies: "
                )
            )

            recommendations = (

                service.user_recommender
                .recommend_movies(
                    user_id,
                    similar_users,
                    top_n
                )

            )

            print("\nRecommendations:\n")

            for movie in recommendations:

                print(
                    movie["movie"],
                    " | score:",
                    movie["score"]
                )

        elif choice == "2":

            movie_name = input(
                "Movie Name: "
            )

            result = (
                service.movie_recommender
                .search_movie(
                    movie_name
                )
            )

            if not result["found"]:

                print(
                    "\nMovie not found."
                )

                print(
                    "\nSuggestions:"
                )

                for movie in (
                        result["suggestions"]
                ):
                    print(movie)

                continue

            top_n = int(
                input(
                    "Number of Similar Movies: "
                )
            )

            recommendations = (

                service.movie_recommender
                .recommend_similar_movies(
                    result["movie"],
                    top_n
                )

            )

            print(
                "\nSimilar Movies:\n"
            )

            for movie in recommendations:

                print(
                    movie["movie"],
                    "| similarity:",
                    movie["similarity"]
                )

        elif choice == "3":

            movie_name = input(
                "Movie Name: "
            )

            result = (
                service.movie_recommender
                .search_movie(
                    movie_name
                )
            )

            print(result)

        elif choice == "4":

            movie_name = input(
                "Movie Name: "
            )

            result = (
                service
                .svd_recommender
                .search_movie(
                    movie_name
                )
            )

            if not result["found"]:

                print(
                    "Movie not found."
                )

                continue
        
            recommendations = (

                service
                .svd_recommender
                .recommend_similar_movies(
                    result["movie"],
                    top_n=10
                )

            )

            print(
                "\nSVD Recommendations:\n"
            )

            for movie in recommendations:

                print(movie)

        elif choice == "5":
            break

        else:
            print(
                "Invalid choice."
            )


if __name__ == "__main__":
    main()