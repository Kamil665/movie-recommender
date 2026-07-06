import streamlit as st

from models.recommender import MovieRecommender


# ==========================================
# Загрузка рекомендательной системы
# ==========================================
@st.cache_resource
def load_recommender():

    recommender = MovieRecommender()

    recommender.load_data()

    recommender.prepare_data()

    recommender.train()

    return recommender


recommender = load_recommender()

# ==========================================
# Интерфейс
# ==========================================
st.title("🎬 Movie Recommendation System")

st.write(
    "Рекомендательная система фильмов "
    "на Python 3.13"
)

# ==========================================
# Ввод ID пользователя
# ==========================================
user_id = st.number_input(
    "Введите ID пользователя",
    min_value=1,
    step=1
)

# ==========================================
# Кнопка рекомендаций
# ==========================================
if st.button("Получить рекомендации"):

    recommendations = recommender.recommend(user_id)

    st.subheader("Рекомендуемые фильмы:")

    for movie in recommendations:

        st.write(f"✅ {movie}")