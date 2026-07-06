import pandas as pd
import numpy as np

from sklearn.metrics.pairwise import cosine_similarity
from scipy.sparse import csr_matrix


class MovieRecommender:

    def __init__(self):

        self.movies = None
        self.ratings = None

        self.user_item_matrix = None

        self.user_similarity = None

    # ==========================================
    # Загрузка данных
    # ==========================================
    def load_data(self):

        self.movies = pd.read_csv("data/movies.csv")

        self.ratings = pd.read_csv("data/ratings.csv")

        print("Movies shape:", self.movies.shape)

        print("Ratings shape:", self.ratings.shape)

    # ==========================================
    # Подготовка данных
    # ==========================================
    def prepare_data(self):

        self.user_item_matrix = self.ratings.pivot_table(
            index='userId',
            columns='movieId',
            values='rating'
        ).fillna(0)

        print("User-item matrix created")

    # ==========================================
    # Обучение модели
    # ==========================================
    def train(self):

        sparse_matrix = csr_matrix(self.user_item_matrix.values)

        self.user_similarity = cosine_similarity(sparse_matrix)

        print("Model trained")

    # ==========================================
    # Получение похожих пользователей
    # ==========================================
    def get_similar_users(self, user_id, top_n=5):

        if user_id not in self.user_item_matrix.index:

            return []

        user_index = list(
            self.user_item_matrix.index
        ).index(user_id)

        similarity_scores = list(
            enumerate(self.user_similarity[user_index])
        )

        similarity_scores = sorted(
            similarity_scores,
            key=lambda x: x[1],
            reverse=True
        )

        similar_users = []

        for i, score in similarity_scores[1:top_n+1]:

            similar_user_id = self.user_item_matrix.index[i]

            similar_users.append(similar_user_id)

        return similar_users

    # ==========================================
    # Рекомендации фильмов
    # ==========================================
    def recommend(self, user_id, n=10):

        if user_id not in self.user_item_matrix.index:

            return ["User not found"]

        similar_users = self.get_similar_users(user_id)

        watched_movies = set(
            self.ratings[
                self.ratings['userId'] == user_id
            ]['movieId']
        )

        recommendations = {}

        for similar_user in similar_users:

            similar_user_movies = self.ratings[
                self.ratings['userId'] == similar_user
            ]

            for _, row in similar_user_movies.iterrows():

                movie_id = row['movieId']

                rating = row['rating']

                if movie_id not in watched_movies:

                    if movie_id not in recommendations:

                        recommendations[movie_id] = rating

                    else:

                        recommendations[movie_id] += rating

        sorted_movies = sorted(
            recommendations.items(),
            key=lambda x: x[1],
            reverse=True
        )

        top_movies = sorted_movies[:n]

        result = []

        for movie_id, score in top_movies:

            movie_title = self.movies[
                self.movies['movieId'] == movie_id
            ]['title'].values

            if len(movie_title) > 0:

                result.append(movie_title[0])

        return result


# ==========================================
# Запуск отдельно
# ==========================================
if __name__ == "__main__":

    recommender = MovieRecommender()

    recommender.load_data()

    recommender.prepare_data()

    recommender.train()

    user_id = 1

    recommendations = recommender.recommend(user_id)

    print("\nRecommendations:\n")

    for movie in recommendations:

        print(movie)