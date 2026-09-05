import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent


class Config:
    BASE_DIR = BASE_DIR
    SECRET_KEY = os.environ.get("SECRET_KEY", "dev-secret-key-change-in-production")

    UPLOAD_FOLDER = BASE_DIR / "uploads"
    VECTORSTORE_FOLDER = BASE_DIR / "vectorstore"
    LOGS_FOLDER = BASE_DIR / "logs"

    MAX_CONTENT_LENGTH = 16 * 1024 * 1024
    ALLOWED_EXTENSIONS = {"pdf", "docx", "txt"}

    # HuggingFace models
    EMBEDDING_MODEL = os.environ.get("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    LLM_MODEL = os.environ.get("LLM_MODEL", "google/flan-t5-base")
    HF_TOKEN = os.environ.get("HF_TOKEN", "")

    CHUNK_SIZE = 1000
    CHUNK_OVERLAP = 200
    TOP_K_RESULTS = 5
    FETCH_K_RESULTS = 12  # candidate pool pulled from Chroma before dedup/threshold filtering
    SIMILARITY_THRESHOLD = 0.35
    MAX_CHUNKS_PER_SOURCE = 2  # cap how many chunks from the same document can crowd the context

    DEFAULT_ADMIN_EMAIL = os.environ.get("ADMIN_EMAIL", "admin@company.com")
    DEFAULT_ADMIN_PASSWORD = os.environ.get("ADMIN_PASSWORD", "admin123")
    DEFAULT_EMPLOYEE_EMAIL = os.environ.get("EMPLOYEE_EMAIL", "employee@company.com")
    DEFAULT_EMPLOYEE_PASSWORD = os.environ.get("EMPLOYEE_PASSWORD", "employee123")
