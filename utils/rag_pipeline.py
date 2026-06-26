import logging
import re

from langchain_huggingface import HuggingFacePipeline
from transformers import pipeline

from config import Config
from utils.vector_store import similarity_search

logger = logging.getLogger(__name__)

NOT_FOUND_MESSAGE = "Information not found in knowledge base."
MAX_PROMPT_CHARS = 1800
_llm = None


def _get_llm() -> HuggingFacePipeline:
    global _llm
    if _llm is None:
        logger.info("Loading HuggingFace LLM: %s", Config.LLM_MODEL)
        pipe = pipeline(
            "text2text-generation",
            model=Config.LLM_MODEL,
            token=Config.HF_TOKEN or None,
            max_new_tokens=256,
        )
        _llm = HuggingFacePipeline(pipeline=pipe)
    return _llm


def _extract_topic(query: str) -> str:
    words = re.findall(r"\b\w+\b", query.lower())
    stopwords = {"the", "a", "an", "is", "are", "what", "how", "when", "where", "who", "why", "do", "does", "to", "of", "in", "for", "on", "with", "and", "or"}
    keywords = [w for w in words if w not in stopwords and len(w) > 2]
    return " ".join(keywords[:5]) if keywords else query[:50]


def _truncate_text(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    trimmed = text[:max_chars].rsplit(" ", 1)[0]
    return trimmed + "..."


def _build_context(results: list) -> tuple[str, list, float]:
    if not results:
        return "", [], 0.0

    relevant = [(doc, score) for doc, score in results if score >= Config.SIMILARITY_THRESHOLD]
    if not relevant:
        best = max((float(s) for _, s in results), default=0.0)
        return "", [], best

    context_parts, sources, scores = [], [], []
    for i, (doc, score) in enumerate(relevant, 1):
        filename = doc.metadata.get("filename", "Unknown")
        excerpt = doc.page_content[:300].strip()
        if len(doc.page_content) > 300:
            excerpt += "..."
        context_parts.append(f"[{filename}]\n{excerpt}")
        doc_id = doc.metadata.get("document_id")
        sources.append({
            "filename": filename,
            "excerpt": excerpt,
            "confidence": round(float(score) * 100, 1),
            "document_id": int(doc_id) if doc_id is not None else None,
        })
        scores.append(float(score))

    avg = sum(scores) / len(scores)
    return "\n\n".join(context_parts), sources, avg


def query_rag(question: str, chat_history: list = None, document_ids: list = None) -> dict:
    chat_history = chat_history or []
    topic = _extract_topic(question)

    try:
        results = similarity_search(question, document_ids=document_ids)
    except Exception as exc:
        logger.error("Search failed: %s", exc)
        return {"answer": NOT_FOUND_MESSAGE, "sources": [], "confidence": 0.0, "topic": topic, "not_found": True}

    context, sources, confidence = _build_context(results)
    if not context:
        return {
            "answer": NOT_FOUND_MESSAGE,
            "sources": [],
            "confidence": round(float(confidence) * 100, 1),
            "topic": topic,
            "not_found": True,
        }

    history_text = ""
    for msg in chat_history[-4:]:
        role = "User" if msg["role"] == "user" else "Assistant"
        history_text += f"{role}: {msg['content']}\n"

    prompt = f"""Answer the question using only the context below. If the answer is not in the context, say: "{NOT_FOUND_MESSAGE}"

Context:
{context}

{history_text}
Question: {question}
Answer:"""
    prompt = _truncate_text(prompt, MAX_PROMPT_CHARS)

    try:
        answer = _get_llm().invoke(prompt).strip()
        not_found = NOT_FOUND_MESSAGE.lower() in answer.lower()
        return {
            "answer": answer,
            "sources": sources,
            "confidence": round(float(confidence) * 100, 1),
            "topic": topic,
            "not_found": not_found,
        }
    except Exception as exc:
        logger.error("LLM failed: %s", exc)
        return {
            "answer": f"Error generating response: {exc}",
            "sources": sources,
            "confidence": round(float(confidence) * 100, 1),
            "topic": topic,
            "not_found": False,
        }


def process_document(file_path: str, file_type: str, document_id: int, filename: str) -> int:
    from utils.document_loader import load_document
    from utils.text_splitter import split_documents
    from utils.vector_store import add_documents

    documents = load_document(file_path, file_type)
    chunks = split_documents(documents)
    if not chunks:
        raise ValueError("No content could be extracted from the document.")
    return add_documents(chunks, document_id, filename)
