import os
from google import genai

# Берем API-ключ из переменной окружения
api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    raise ValueError("Не найден GEMINI_API_KEY. Установите переменную окружения с вашим ключом.")

# Создаем клиент
client = genai.Client(api_key=api_key)

# Отправляем запрос к модели Gemini 2.0 Flash
response = client.models.generate_content(
    model="gemini-2.0-flash",
    # contents=["How does AI work?"]
    contents=["какой сегодня день ?"])


# Сохраняем текст ответа в переменную
response_text = response.text

# Выводим текст на экран
print(response_text)
