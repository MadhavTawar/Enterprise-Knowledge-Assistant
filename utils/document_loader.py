import logging
from pathlib import Path

from langchain_community.document_loaders import (
    Docx2txtLoader,
    PyPDFLoader,
    TextLoader,
)

logger = logging.getLogger(__name__)


def load_document(file_path: str, file_type: str) -> list:
    """Load and extract text from PDF, DOCX, or TXT files."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    file_type = file_type.lower()

    try:
        if file_type == "pdf":
            loader = PyPDFLoader(str(path))
        elif file_type == "docx":
            loader = Docx2txtLoader(str(path))
        elif file_type == "txt":
            loader = TextLoader(str(path), encoding="utf-8")
        else:
            raise ValueError(f"Unsupported file type: {file_type}")

        documents = loader.load()
        for doc in documents:
            doc.metadata["source"] = path.name
            doc.metadata["file_type"] = file_type

        logger.info("Loaded %d pages/sections from %s", len(documents), path.name)
        return documents
    except Exception as exc:
        logger.error("Failed to load document %s: %s", file_path, exc)
        raise
