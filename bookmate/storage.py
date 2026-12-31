from typing import Protocol
from uuid import uuid4

from langchain_core.documents import Document
from qdrant_client import QdrantClient, models

from bookmate.config import Settings
from bookmate.errors import BookNotFound, EmbeddingModelMismatch


class BookStore(Protocol):
    def add(
        self,
        book_id: str,
        chunks: list[Document],
        vectors: list[list[float]],
        embedding_model: str,
    ) -> None: ...

    def validate_book(self, book_id: str, embedding_model: str) -> None: ...

    def search(
        self, book_id: str, vector: list[float], limit: int, chapter_limit: int | None = None
    ) -> list[Document]: ...

    def all_chunks(self, book_id: str, chapter_limit: int | None = None) -> list[Document]: ...

    def delete(self, book_id: str) -> None: ...

    def close(self) -> None: ...


class QdrantBookStore:
    def __init__(self, client: QdrantClient) -> None:
        self.client = client

    @staticmethod
    def collection_name(book_id: str) -> str:
        return f"book_{book_id}"

    def add(
        self,
        book_id: str,
        chunks: list[Document],
        vectors: list[list[float]],
        embedding_model: str,
    ) -> None:
        collection = self.collection_name(book_id)
        self.client.create_collection(
            collection_name=collection,
            vectors_config=models.VectorParams(
                size=len(vectors[0]), distance=models.Distance.COSINE
            ),
        )
        try:
            for start in range(0, len(chunks), 64):
                self.client.upsert(
                    collection_name=collection,
                    wait=True,
                    points=[
                        models.PointStruct(
                            id=str(uuid4()),
                            vector=vectors[index],
                            payload={
                                "text": chunks[index].page_content,
                                **chunks[index].metadata,
                                "embedding_model": embedding_model,
                            },
                        )
                        for index in range(start, min(start + 64, len(chunks)))
                    ],
                )
        except Exception:
            self.client.delete_collection(collection)
            raise

    def validate_book(self, book_id: str, embedding_model: str) -> None:
        collection = self.collection_name(book_id)
        if not self.client.collection_exists(collection):
            raise BookNotFound("Book not found. Upload a PDF first.")
        points, _ = self.client.scroll(collection, limit=1, with_payload=True, with_vectors=False)
        if points and (points[0].payload or {}).get("embedding_model") != embedding_model:
            raise EmbeddingModelMismatch("The embedding model changed. Re-upload this book.")

    @staticmethod
    def _chapter_filter(chapter_limit: int | None) -> models.Filter | None:
        if chapter_limit is None:
            return None
        if chapter_limit < 1:
            raise ValueError("The completed chapter must be positive.")
        return models.Filter(
            must=[
                models.FieldCondition(key="chapter", range=models.Range(gte=1, lte=chapter_limit))
            ]
        )

    def search(
        self, book_id: str, vector: list[float], limit: int, chapter_limit: int | None = None
    ) -> list[Document]:
        results = self.client.query_points(
            collection_name=self.collection_name(book_id),
            query=vector,
            limit=limit,
            with_payload=True,
            query_filter=self._chapter_filter(chapter_limit),
        )
        return [self._document(point) for point in results.points]

    @staticmethod
    def _document(point: models.ScoredPoint | models.Record) -> Document:
        payload = point.payload or {}
        return Document(
            id=str(point.id),
            page_content=payload["text"],
            metadata={
                "page": payload["page"],
                "filename": payload["filename"],
                **({"chapter": payload["chapter"]} if "chapter" in payload else {}),
            },
        )

    def all_chunks(self, book_id: str, chapter_limit: int | None = None) -> list[Document]:
        documents = []
        offset = None
        while True:
            points, offset = self.client.scroll(
                collection_name=self.collection_name(book_id),
                limit=256,
                offset=offset,
                with_payload=True,
                with_vectors=False,
                scroll_filter=self._chapter_filter(chapter_limit),
            )
            documents.extend(self._document(point) for point in points)
            if offset is None:
                return documents

    def close(self) -> None:
        self.client.close()

    def delete(self, book_id: str) -> None:
        collection = self.collection_name(book_id)
        if self.client.collection_exists(collection):
            self.client.delete_collection(collection)


def create_book_store(settings: Settings) -> BookStore:
    settings.vector_store_path.mkdir(parents=True, exist_ok=True)
    return QdrantBookStore(QdrantClient(path=str(settings.vector_store_path)))
