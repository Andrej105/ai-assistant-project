import os
import sys
from enum import StrEnum
from pathlib import Path

import psycopg
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pgvector import Vector
from pgvector.psycopg import register_vector

load_dotenv()


BASE_DIR = Path(__file__).resolve().parent

DATABASE_URL = os.environ["DATABASE_URL"]

EMBEDDING_MODEL = "gemini-embedding-001"
DIMENSIONS = 768


class EmbeddingTaskType(StrEnum):
    RETRIEVAL_DOCUMENT = "RETRIEVAL_DOCUMENT"
    RETRIEVAL_QUERY = "RETRIEVAL_QUERY"


def embed(
    texts: list[str],
    task_type: EmbeddingTaskType,
) -> list[list[float]]:
    with genai.Client(
        api_key=os.environ["GEMINI_API_KEY"]
    ) as client:
        response = client.models.embed_content(
            model=EMBEDDING_MODEL,
            contents=texts,
            config=types.EmbedContentConfig(
                task_type=task_type,
                output_dimensionality=DIMENSIONS,
            ),
        )

        embeddings = response.embeddings or []

        return [
            embedding.values or []
            for embedding in embeddings
        ]


def index_documents():
    paths = (BASE_DIR / "data" / "docs").glob("*")
    doc_texts = [path.read_text() for path in paths]

    with psycopg.connect(DATABASE_URL) as conn:
        conn.execute(
            "CREATE EXTENSION IF NOT EXISTS vector"
        )

        query = """
        CREATE TABLE IF NOT EXISTS chunks (
            id SERIAL PRIMARY KEY,
            content TEXT NOT NULL,
            embedding VECTOR(768) NOT NULL
        )
        """

        conn.execute(query)

        register_vector(conn)

        vectors = embed(
            texts=doc_texts,
            task_type=EmbeddingTaskType.RETRIEVAL_DOCUMENT,
        )

        for text, vector in zip(doc_texts, vectors):
            conn.execute(
                """
                INSERT INTO chunks (content, embedding)
                VALUES (%s, %s)
                """,
                (text, Vector(vector)),
            )

        conn.commit()

    print("Документы добавлены")

def search(question: str, top_k: int = 3):
    with psycopg.connect(DATABASE_URL) as conn:
        register_vector(conn)

        question_vector = Vector(
            embed(
                texts=[question],
                task_type=EmbeddingTaskType.RETRIEVAL_QUERY,
            )[0]
        )

        result = conn.execute(
            """
            SELECT
                id,
                content,
                embedding <=> %s AS distance
            FROM chunks
            ORDER BY distance
            LIMIT %s
            """,
            (question_vector, top_k),
        )

        return result.fetchall()

def main():
    if "index" in sys.argv:
        index_documents()
        print("Документы проиндексированы")
        return

    while True:
        question = input("Введите вопрос: ")

        for id, content, distance in search(question):
            print(f"ID: {id} | Distance: {distance:.4f}")
            print(content)
            print("-------------------------")


if __name__ == "__main__":
    main()