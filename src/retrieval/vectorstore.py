"""ChromaDB vector store for document storage and similarity search."""

from typing import Optional

import chromadb
from chromadb.config import Settings
import structlog

from .ingestion import Document

logger = structlog.get_logger(__name__)


class RetrievalResult:
    """A single retrieval result with score."""

    def __init__(self, document: Document, score: float):
        self.document = document
        self.score = score

    def to_dict(self) -> dict:
        return {
            "content": self.document.content,
            "metadata": self.document.metadata,
            "score": round(self.score, 4),
            "doc_id": self.document.doc_id,
        }


class VectorStore:
    """ChromaDB-backed vector store with document management."""

    def __init__(
        self,
        persist_directory: str = "./chroma_data",
        collection_name: str = "agent_knowledge",
    ):
        self._client = chromadb.Client(
            Settings(
                chroma_db_impl="duckdb+parquet",
                persist_directory=persist_directory,
                anonymized_telemetry=False,
            )
        )
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        self._persist_dir = persist_directory
        logger.info(
            "vectorstore_initialized",
            collection=collection_name,
            persist_dir=persist_directory,
        )

    def add_documents(
        self,
        documents: list[Document],
        embeddings: list[list[float]],
    ) -> int:
        """Add documents with pre-computed embeddings to the store."""
        if len(documents) != len(embeddings):
            raise ValueError(
                f"Document count ({len(documents)}) != embedding count ({len(embeddings)})"
            )

        if not documents:
            return 0

        ids = [doc.doc_id for doc in documents]
        contents = [doc.content for doc in documents]
        metadatas = [doc.metadata for doc in documents]

        # ChromaDB upsert handles duplicates
        self._collection.upsert(
            ids=ids,
            documents=contents,
            embeddings=embeddings,
            metadatas=metadatas,
        )

        logger.info("documents_added", count=len(documents))
        return len(documents)

    def search(
        self,
        query_embedding: list[float],
        top_k: int = 5,
        filter_metadata: Optional[dict] = None,
        similarity_threshold: float = 0.0,
    ) -> list[RetrievalResult]:
        """Search for similar documents using a query embedding."""
        where = filter_metadata if filter_metadata else None

        results = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            where=where,
        )

        retrieval_results = []
        if results and results["documents"] and results["documents"][0]:
            for i, content in enumerate(results["documents"][0]):
                # ChromaDB returns distances; convert to similarity
                distance = results["distances"][0][i] if results["distances"] else 0
                similarity = 1.0 - distance

                if similarity < similarity_threshold:
                    continue

                metadata = (
                    results["metadatas"][0][i] if results["metadatas"] else {}
                )
                doc_id = results["ids"][0][i] if results["ids"] else ""

                doc = Document(
                    content=content,
                    metadata=metadata,
                    doc_id=doc_id,
                )
                retrieval_results.append(RetrievalResult(doc, similarity))

        logger.debug(
            "search_complete",
            results=len(retrieval_results),
            top_k=top_k,
            threshold=similarity_threshold,
        )
        return retrieval_results

    def delete_documents(self, doc_ids: list[str]) -> int:
        """Delete documents by their IDs."""
        if not doc_ids:
            return 0
        self._collection.delete(ids=doc_ids)
        logger.info("documents_deleted", count=len(doc_ids))
        return len(doc_ids)

    def get_collection_stats(self) -> dict:
        """Get statistics about the vector store collection."""
        count = self._collection.count()
        return {
            "document_count": count,
            "collection_name": self._collection.name,
            "persist_directory": self._persist_dir,
        }

    def clear(self):
        """Clear all documents from the collection."""
        # Recreate the collection
        self._client.delete_collection(self._collection.name)
        self._collection = self._client.get_or_create_collection(
            name=self._collection.name,
            metadata={"hnsw:space": "cosine"},
        )
        logger.info("vectorstore_cleared")
