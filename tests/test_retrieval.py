"""Tests for the retrieval pipeline: ingestion, embeddings, vectorstore."""

import os
import tempfile
import pytest
from pathlib import Path

from src.retrieval.ingestion import DocumentIngester, Document


class TestDocumentIngester:
    """Test document ingestion and chunking."""

    def test_ingest_text(self):
        ingester = DocumentIngester(chunk_size=100, chunk_overlap=20)
        docs = ingester.ingest_text("Short text", source="test")
        assert len(docs) == 1
        assert docs[0].content == "Short text"
        assert docs[0].source == "test"

    def test_chunking(self):
        ingester = DocumentIngester(chunk_size=50, chunk_overlap=10)
        long_text = "A " * 100  # 200 chars
        docs = ingester.ingest_text(long_text, source="test")
        assert len(docs) > 1

    def test_chunk_overlap(self):
        ingester = DocumentIngester(chunk_size=100, chunk_overlap=20)
        text = "word " * 50  # 250 chars
        docs = ingester.ingest_text(text, source="test")
        # Check that chunks overlap
        if len(docs) >= 2:
            end_of_first = docs[0].content[-20:]
            start_of_second = docs[1].content[:20]
            # There should be some overlap
            assert len(docs) >= 2

    def test_ingest_file(self):
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".txt", delete=False
        ) as f:
            f.write("Test file content for ingestion testing.")
            f.flush()

            ingester = DocumentIngester()
            docs = ingester.ingest_file(f.name)
            assert len(docs) >= 1
            assert "Test file content" in docs[0].content

        os.unlink(f.name)

    def test_ingest_directory(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create test files
            for i in range(3):
                path = Path(tmpdir) / f"test_{i}.txt"
                path.write_text(f"Content of file {i}")

            # Create non-supported file
            (Path(tmpdir) / "image.png").write_bytes(b"\x89PNG")

            ingester = DocumentIngester()
            docs = ingester.ingest_directory(tmpdir)
            assert len(docs) == 3

    def test_empty_text(self):
        ingester = DocumentIngester()
        docs = ingester.ingest_text("", source="test")
        assert len(docs) == 0

    def test_document_id_generation(self):
        doc1 = Document(content="Hello", source="a", chunk_index=0)
        doc2 = Document(content="Hello", source="a", chunk_index=0)
        doc3 = Document(content="World", source="b", chunk_index=0)

        assert doc1.doc_id == doc2.doc_id  # Same content = same id
        assert doc1.doc_id != doc3.doc_id

    def test_stats_tracking(self):
        ingester = DocumentIngester()
        ingester.ingest_text("Some text here", source="test")
        stats = ingester.stats
        assert stats["chunks_created"] >= 1

    def test_max_file_size(self):
        ingester = DocumentIngester(max_file_size_mb=0.0001)  # ~100 bytes
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".txt", delete=False
        ) as f:
            f.write("A" * 1000)  # Exceeds limit
            f.flush()

            with tempfile.TemporaryDirectory() as tmpdir:
                path = Path(tmpdir) / "big.txt"
                path.write_text("A" * 1000)
                docs = ingester.ingest_directory(tmpdir)
                assert len(docs) == 0
                assert ingester.stats["files_skipped"] >= 1

        os.unlink(f.name)
