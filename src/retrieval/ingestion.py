"""Document ingestion pipeline: load, chunk, and prepare documents for embedding."""

import hashlib
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import structlog

logger = structlog.get_logger(__name__)


@dataclass
class Document:
    """A document chunk ready for embedding and storage."""
    content: str
    metadata: dict = field(default_factory=dict)
    doc_id: str = ""
    source: str = ""
    chunk_index: int = 0

    def __post_init__(self):
        if not self.doc_id:
            self.doc_id = hashlib.sha256(
                f"{self.source}:{self.chunk_index}:{self.content[:100]}".encode()
            ).hexdigest()[:16]


class DocumentIngester:
    """Ingest documents from files with configurable chunking."""

    SUPPORTED_EXTENSIONS = {".txt", ".md", ".py", ".json", ".yaml", ".yml", ".csv"}

    def __init__(
        self,
        chunk_size: int = 512,
        chunk_overlap: int = 64,
        max_file_size_mb: float = 10.0,
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.max_file_size_bytes = int(max_file_size_mb * 1024 * 1024)
        self._stats = {"files_processed": 0, "chunks_created": 0, "files_skipped": 0}

    def ingest_directory(
        self,
        directory: str,
        extensions: Optional[set[str]] = None,
        recursive: bool = True,
    ) -> list[Document]:
        """Ingest all supported files from a directory."""
        dir_path = Path(directory)
        if not dir_path.is_dir():
            raise ValueError(f"Not a directory: {directory}")

        allowed_ext = extensions or self.SUPPORTED_EXTENSIONS
        documents = []

        glob_pattern = "**/*" if recursive else "*"
        for file_path in dir_path.glob(glob_pattern):
            if not file_path.is_file():
                continue
            if file_path.suffix.lower() not in allowed_ext:
                continue
            if file_path.stat().st_size > self.max_file_size_bytes:
                logger.warning("file_too_large", path=str(file_path))
                self._stats["files_skipped"] += 1
                continue

            try:
                file_docs = self.ingest_file(str(file_path))
                documents.extend(file_docs)
            except Exception as e:
                logger.error("ingestion_error", path=str(file_path), error=str(e))
                self._stats["files_skipped"] += 1

        logger.info(
            "directory_ingestion_complete",
            directory=directory,
            total_documents=len(documents),
            **self._stats,
        )
        return documents

    def ingest_file(self, file_path: str) -> list[Document]:
        """Ingest a single file into document chunks."""
        path = Path(file_path)
        if not path.is_file():
            raise FileNotFoundError(f"File not found: {file_path}")

        content = path.read_text(encoding="utf-8", errors="replace")
        chunks = self._chunk_text(content)
        self._stats["files_processed"] += 1

        documents = []
        for i, chunk in enumerate(chunks):
            doc = Document(
                content=chunk,
                metadata={
                    "source_file": str(path.name),
                    "source_path": str(path),
                    "file_type": path.suffix,
                    "chunk_index": i,
                    "total_chunks": len(chunks),
                },
                source=str(path),
                chunk_index=i,
            )
            documents.append(doc)

        self._stats["chunks_created"] += len(documents)
        logger.debug(
            "file_ingested",
            path=file_path,
            chunks=len(documents),
            content_length=len(content),
        )
        return documents

    def ingest_text(
        self, text: str, source: str = "direct_input", metadata: Optional[dict] = None
    ) -> list[Document]:
        """Ingest raw text into document chunks."""
        chunks = self._chunk_text(text)
        documents = []
        for i, chunk in enumerate(chunks):
            doc = Document(
                content=chunk,
                metadata={**(metadata or {}), "source": source, "chunk_index": i},
                source=source,
                chunk_index=i,
            )
            documents.append(doc)
        return documents

    def _chunk_text(self, text: str) -> list[str]:
        """Split text into overlapping chunks."""
        if len(text) <= self.chunk_size:
            return [text] if text.strip() else []

        chunks = []
        start = 0
        while start < len(text):
            end = start + self.chunk_size

            # Try to break at sentence or paragraph boundary
            if end < len(text):
                # Look for paragraph break
                para_break = text.rfind("\n\n", start, end)
                if para_break > start + self.chunk_size // 2:
                    end = para_break + 2
                else:
                    # Look for sentence break
                    for sep in [". ", ".\n", "! ", "? "]:
                        sent_break = text.rfind(sep, start, end)
                        if sent_break > start + self.chunk_size // 2:
                            end = sent_break + len(sep)
                            break

            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)

            start = end - self.chunk_overlap
            if start >= len(text):
                break

        return chunks

    @property
    def stats(self) -> dict:
        return dict(self._stats)
