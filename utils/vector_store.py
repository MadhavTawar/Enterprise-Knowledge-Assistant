import logging
import shutil

from langchain_community.vectorstores import FAISS

from config import Config
from utils.embeddings import get_embeddings

logger = logging.getLogger(__name__)

_store = None


def _index_path():
    return Config.VECTORSTORE_FOLDER / "faiss_index"


def _get_store() -> FAISS | None:
    global _store
    if _store is None and _index_path().exists():
        _store = FAISS.load_local(
            str(_index_path()),
            get_embeddings(),
            allow_dangerous_deserialization=True,
        )
    return _store


def _save(store: FAISS) -> None:
    global _store
    Config.VECTORSTORE_FOLDER.mkdir(parents=True, exist_ok=True)
    store.save_local(str(_index_path()))
    _store = store


def add_documents(chunks: list, document_id: int, filename: str) -> int:
    for chunk in chunks:
        chunk.metadata["document_id"] = document_id
        chunk.metadata["filename"] = filename

    store = _get_store()
    if store is None:
        store = FAISS.from_documents(chunks, get_embeddings())
    else:
        store.add_documents(chunks)
    _save(store)
    logger.info("Added %d chunks for %s (id=%d)", len(chunks), filename, document_id)
    return len(chunks)


def delete_document_vectors(document_id: int) -> None:
    store = _get_store()
    if not store:
        return
    ids = [
        doc_id for doc_id, doc in store.docstore._dict.items()
        if doc.metadata.get("document_id") == document_id
    ]
    if ids:
        store.delete(ids)
        _save(store)


def _distance_to_relevance(distance) -> float:
    """Map FAISS L2 distance to a 0–1 relevance score."""
    return float(1.0 / (1.0 + distance))


def similarity_search(query: str, k: int = None, document_ids: list = None) -> list:
    k = k or Config.TOP_K_RESULTS
    store = _get_store()
    if not store:
        return []

    results = [
        (doc, _distance_to_relevance(dist))
        for doc, dist in store.similarity_search_with_score(query, k=k * 3)
    ]
    if document_ids:
        results = [
            (doc, score) for doc, score in results
            if doc.metadata.get("document_id") in document_ids
        ]
    return results[:k]


def get_total_embeddings() -> int:
    store = _get_store()
    return len(store.docstore._dict) if store else 0


def rebuild_vectorstore() -> None:
    global _store
    _store = None
    if Config.VECTORSTORE_FOLDER.exists():
        shutil.rmtree(Config.VECTORSTORE_FOLDER)
    Config.VECTORSTORE_FOLDER.mkdir(parents=True, exist_ok=True)
