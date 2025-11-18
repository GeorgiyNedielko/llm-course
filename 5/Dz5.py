import os
from dotenv import load_dotenv
from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

def summarize_url(url: str) -> str:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY не найден в переменных окружения")

    # 1. Загружаем страницу
    loader = WebBaseLoader(url)
    docs = loader.load()

    # 2. Режем текст на куски (на случай длинной страницы)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=2000,
        chunk_overlap=200,
    )
    split_docs = splitter.split_documents(docs)

    # Склеиваем содержимое всех кусочков в один текст
    full_text = "\n\n".join(doc.page_content for doc in split_docs)

    # 3. Настраиваем модель OpenAI
    llm = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0,
    )

    # 4. Промпт: как именно суммаризируем
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "Ты помощник, который кратко и понятно пересказывает текст."),
            (
                "human",
                "Сделай содержательное резюме следующего текста на русском языке. "
                "Выдели ключевые мысли и структуру:\n\n{context}",
            ),
        ]
    )

    # 5. "Цепочка": промпт → модель (LCEL-стиль)
    chain = prompt | llm

    # 6. Запуск
    result = chain.invoke({"context": full_text})

    # result – объект сообщения, нам нужен текст
    return result.content


if __name__ == "__main__":
    url = input("Введите URL страницы: ").strip()
    print("\n=== Summary ===\n")
    print(summarize_url(url))


# Вариант один, работает только с маленькими текстами до  60 000 символов

