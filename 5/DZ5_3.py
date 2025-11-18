import os
import time
from dotenv import load_dotenv

# Загружаем переменные окружения из .env (должен быть OPENAI_API_KEY)
load_dotenv()

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from openai import RateLimitError


# ---------- 1. Загрузка и подготовка документа ----------

FILE_PATH = r"C:\Users\georg\llm-course\5\Pyshkin.txt"

loader = TextLoader(FILE_PATH, encoding="utf-8")
documents = loader.load()

if not documents:
    raise RuntimeError("Не удалось загрузить документ. Проверь путь к файлу Pyshkin.txt")

print(f"Загружено документов: {len(documents)}")
print(f"Длина текста первого документа: {len(documents[0].page_content)} символов")

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
)

docs = text_splitter.split_documents(documents)
print(f"Чанков после разбиения: {len(docs)}")

if not docs:
    raise RuntimeError("После разбиения нет ни одного чанка. Файл, возможно, пустой.")


# ---------- 2. Эмбеддинги (HuggingFace, бесплатно) + FAISS ----------

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vectorstore = FAISS.from_documents(docs, embeddings)
retriever = vectorstore.as_retriever()


# ---------- 3. Модель и промпт ----------

llm = ChatOpenAI(
    model="gpt-4o-mini",  # можно поменять на другую доступную модель
    temperature=0,
)

prompt = ChatPromptTemplate.from_template(
    "Ты помощник по работе с документами.\n"
    "Отвечай ТОЛЬКО на основе приведённого контекста.\n"
    "Если ответа в контексте нет — честно скажи, что не знаешь.\n\n"
    "Контекст:\n{context}\n\n"
    "Вопрос: {question}\n\n"
    "Ответ:"
)


def format_docs(docs):
    return "\n\n".join(d.page_content for d in docs)


# ---------- 4. Цепочка вопрос–ответ (RAG) ----------

rag_chain = (
    {
        "context": retriever | format_docs,
        "question": RunnablePassthrough(),
    }
    | prompt
    | llm
    | StrOutputParser()
)


def ask(question: str) -> str:
    """Задать вопрос по документу и получить текстовый ответ."""
    try:
        return rag_chain.invoke(question)
    except RateLimitError:
        print(
            "\n[ВНИМАНИЕ] Превышен лимит запросов OpenAI (429). "
            "Подожди 20–30 секунд и попробуй ещё раз.\n"
        )
        # Можно вернуть пустую строку, чтобы основной цикл не падал
        return ""
    except Exception as e:
        print(f"\n[ОШИБКА] Что-то пошло не так: {e}\n")
        return ""


# ---------- 5. Простой CLI-интерфейс ----------

if __name__ == "__main__":
    print("Готово! Можно задавать вопросы по файлу Pyshkin.txt.")
    print("Пустой ввод — выход.\n")

    while True:
        q = input("Вопрос: ").strip()
        if not q:
            break
        answer = ask(q)
        if answer:
            print("\nОтвет:")
            print(answer)
            print("\n" + "-" * 60 + "\n")
