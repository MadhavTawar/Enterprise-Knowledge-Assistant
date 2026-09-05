import logging
import uuid

import chromadb
from langchain_chroma import Chroma

from config import Config
from utils.embeddings import get_embeddings

logger = logging.getLogger(__name__)

COLLECTION_NAME = "documents"

_client = None
_store = None


def _get_client() -> chromadb.ClientAPI:
    """Persistent Chroma client backed by local sqlite + parquet storage on disk."""
    global _client
    if _client is None:
        Config.VECTORSTORE_FOLDER.mkdir(parents=True, exist_ok=True)
        _client = chromadb.PersistentClient(path=str(Config.VECTORSTORE_FOLDER))
    return _client


def _get_store() -> Chroma:
    global _store
    if _store is None:
        _store = Chroma(
            client=_get_client(),
            collection_name=COLLECTION_NAME,
            embedding_function=get_embeddings(),
            # cosine distance plays nicer with normalized sentence-transformer embeddings
            # than Chroma's default L2 space
            collection_metadata={"hnsw:space": "cosine"},
        )
    return _store


def _build_where(document_ids: list = None) -> dict | None:
    if not document_ids:
        return None
    if len(document_ids) == 1:
        return {"document_id": document_ids[0]}
    return {"document_id": {"$in": list(document_ids)}}


def add_documents(chunks: list, document_id: int, filename: str) -> int:
    ids = []
    for i, chunk in enumerate(chunks):
        chunk.metadata["document_id"] = document_id
        chunk.metadata["filename"] = filename
        chunk.metadata["chunk_index"] = i
        ids.append(f"{document_id}-{uuid.uuid4().hex}")

    store = _get_store()
    store.add_documents(chunks, ids=ids)
    logger.info("Added %d chunks for %s (id=%d) to Chroma", len(chunks), filename, document_id)
    return len(chunks)


def delete_document_vectors(document_id: int) -> None:
    store = _get_store()
    # Native metadata-filtered lookup instead of FAISS's manual docstore scan.
    matches = store.get(where={"document_id": document_id})
    ids = matches.get("ids") or []
    if ids:
        store.delete(ids=ids)
    logger.info("Deleted %d vectors for document_id=%d", len(ids), document_id)


def _distance_to_relevance(distance: float) -> float:
    """Map Chroma cosine distance (0=identical .. 2=opposite) to a 0-1 relevance score."""
    return max(0.0, min(1.0, 1.0 - (distance / 2.0)))


def similarity_search(query: str, k: int = None, document_ids: list = None) -> list:
    k = k or Config.TOP_K_RESULTS
    store = _get_store()
    if store._collection.count() == 0:
        return []

    where = _build_where(document_ids)
    results = store.similarity_search_with_score(query, k=k, filter=where)
    return [(doc, _distance_to_relevance(dist)) for doc, dist in results]


def get_total_embeddings() -> int:
    return _get_store()._collection.count()


def rebuild_vectorstore() -> None:
    """Wipe the collection via Chroma's own API. Deliberately does NOT delete the
    persistent directory on disk (shutil.rmtree while Chroma still holds open
    sqlite handles to it causes 'readonly database' errors on the next write) -
    dropping the collection through the client is the supported way to do this."""
    global _store
    client = _get_client()
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass
    _store = None
