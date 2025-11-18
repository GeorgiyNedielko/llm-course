#1 Платный вариант.

# import os
# import numpy as np
# from openai import OpenAI, APIError, RateLimitError, APITimeoutError
# from tenacity import retry, wait_exponential, stop_after_attempt, retry_if_exception_type
# from sklearn.metrics.pairwise import cosine_similarity
#
# import os
# from dotenv import load_dotenv
# from openai import OpenAI
#
# # Загружаем переменные из .env
# load_dotenv()
#
# # Получаем ключ OpenAI
# api_key = os.getenv("OPENAI_API_KEY")
# if not api_key:
#     raise ValueError("Не найден OPENAI_API_KEY. Установите переменную окружения с вашим ключом.")
#
# # Инициализация клиента OpenAI
# client = OpenAI(api_key=api_key)
#
#
# # --- Функция для получения эмбеддингов с retry ---
# @retry(
#     retry=retry_if_exception_type((RateLimitError, APITimeoutError, APIError)),
#     wait=wait_exponential(multiplier=1, min=2, max=30),
#     stop=stop_after_attempt(5),
#     reraise=True
# )
# def get_embedding(text: str, model="text-embedding-3-small"):
#     """Получить эмбеддинг текста с обработкой ошибок и ретраями"""
#     try:
#         response = client.embeddings.create(input=text, model=model, timeout=10)
#         return np.array(response.data[0].embedding)
#     except (RateLimitError, APITimeoutError, APIError) as e:
#         print(f"[!] Ошибка API: {e}. Повтор через некоторое время...")
#         raise e
#
# # --- Функция для поиска наиболее похожего текста ---
# def find_most_similar(query: str, corpus: list):
#     query_emb = get_embedding(query)
#     corpus_embs = [get_embedding(text) for text in corpus]
#
#     similarities = [cosine_similarity([query_emb], [emb])[0][0] for emb in corpus_embs]
#     max_idx = int(np.argmax(similarities))
#     return corpus[max_idx], similarities[max_idx]
#
# # --- Пример использования ---
# if __name__ == "__main__":
#     texts = [
#         "OpenAI создает передовые модели искусственного интеллекта.",
#         "Компания OpenAI разрабатывает нейросети для обработки текста и изображений.",
#         "Погода сегодня солнечная и теплая.",
#         "Футбол — это популярный вид спорта во всем мире."
#     ]
#
#     query = "Разработка искусственного интеллекта компанией OpenAI"
#
#     # Поиск наиболее похожего текста
#     most_similar_text, similarity = find_most_similar(query, texts)
#     print(f"Запрос: {query}")
#     print(f"Наиболее похожий текст: {most_similar_text}")
#     print(f"Сходство: {similarity:.4f}")

#2 Локальный вариант

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity


# --- Mock функция для генерации эмбеддингов ---
def get_embedding_mock(text: str):
    """
    Возвращает псевдо-эмбеддинг для текста,
    чтобы можно было тестировать поиск и сходство.
    """
    # Преобразуем текст в вектор фиксированной длины через хэш
    vector = np.array([hash(word) % 1000 for word in text.split()])
    # Дополняем вектор до длины 10 (для примера)
    if len(vector) < 10:
        vector = np.pad(vector, (0, 10 - len(vector)), 'constant')
    return vector.astype(float)


# --- Пример использования ---
if __name__ == "__main__":
    # text1 = "OpenAI создает передовые модели искусственного интеллекта."
    # text2 = "Компания OpenAI разрабатывает нейросети для обработки текста и изображений."
    text1 = "Олень"
    text2 = "Олень"
    emb1 = get_embedding_mock(text1)
    emb2 = get_embedding_mock(text2)

    sim = cosine_similarity([emb1], [emb2])[0][0]
    print(f"Сходство между текстами (mock): {sim:.4f}")



#3

# pip install sentence-transformers scikit-learn
#
# import numpy as np
# from sentence_transformers import SentenceTransformer
# from sklearn.metrics.pairwise import cosine_similarity
# import os
# os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
#
# # --- Инициализация модели (локальная, бесплатная) ---
# model = SentenceTransformer('all-MiniLM-L6-v2')  # маленькая и быстрая модель
#
# # --- Функция для получения эмбеддингов ---
# def get_embedding(text: str):
#     """Получить эмбеддинг текста локально"""
#     return model.encode(text)
#
# # --- Функция для поиска наиболее похожего текста ---
# def find_most_similar(query: str, corpus: list):
#     query_emb = get_embedding(query)
#     corpus_embs = [get_embedding(text) for text in corpus]
#
#     similarities = [cosine_similarity([query_emb], [emb])[0][0] for emb in corpus_embs]
#     max_idx = int(np.argmax(similarities))
#     return corpus[max_idx], similarities[max_idx]
#
# # --- Пример использования ---
# if __name__ == "__main__":
#     texts = [
#         "OpenAI создает передовые модели искусственного интеллекта.",
#         "Компания OpenAI разрабатывает нейросети для обработки текста и изображений.",
#         "Погода сегодня солнечная и теплая.",
#         "Футбол — это популярный вид спорта во всем мире."
#     ]
#
#     query = "Разработка искусственного интеллекта компанией OpenAI"
#
#     # Поиск наиболее похожего текста
#     most_similar_text, similarity = find_most_similar(query, texts)
#     print(f"Запрос: {query}")
#     print(f"Наиболее похожий текст: {most_similar_text}")
#     print(f"Сходство: {similarity:.4f}")
