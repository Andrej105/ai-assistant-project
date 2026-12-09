from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.ai.embedding import EmbeddingTaskType, embed
from app.config import BASE_DIR
from app.db.session import SessionLocal
from app.repositories.chunks import add_chunks


def main() -> None:
    docs_path = BASE_DIR / "data" / "docs"

    paths = sorted(docs_path.glob("*.md"))

    if not paths:
        print(f"Документы не найдены: {docs_path}")
        return

    texts = [
        path.read_text(encoding="utf-8")
        for path in paths
    ]

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=100,
    )

    chunks = []

    for text in texts:
        chunks.extend(
            splitter.split_text(text)
        )

    if not chunks:
        print("Чанки не созданы")
        return

    vectors = embed(
        chunks,
        EmbeddingTaskType.RETRIEVAL_DOCUMENT,
    )

    with SessionLocal.begin() as db:
        add_chunks(
            db,
            chunks,
            vectors,
        )

    print(f"Документов найдено: {len(texts)}")
    print(f"Чанков добавлено: {len(chunks)}")


if __name__ == "__main__":
    main()