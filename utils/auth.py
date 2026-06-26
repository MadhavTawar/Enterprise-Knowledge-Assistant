import functools
import logging
from pathlib import Path

from flask import flash, g, redirect, request, session, url_for

from config import Config

logger = logging.getLogger(__name__)


class User:
    def __init__(self, row: dict):
        self.id = row["id"]
        self.email = row["email"]
        self.name = row["name"]
        self.role = row["role"]

    @property
    def is_admin(self) -> bool:
        return self.role == "admin"


def get_current_user():
    from database import db
    user_id = session.get("user_id")
    if not user_id:
        return None
    row = db.get_user_by_id(user_id)
    return User(row) if row else None


def login_user(user: User) -> None:
    session.clear()
    session["user_id"] = user.id
    session.modified = True


def logout_user() -> None:
    session.clear()
    session.modified = True


def login_required(view):
    @functools.wraps(view)
    def wrapped(*args, **kwargs):
        if g.user is None:
            flash("Please sign in to continue.", "warning")
            return redirect(url_for("login", next=request.path))
        return view(*args, **kwargs)
    return wrapped


def admin_required(view):
    @functools.wraps(view)
    def wrapped(*args, **kwargs):
        if g.user is None:
            flash("Please sign in to continue.", "warning")
            return redirect(url_for("login"))
        if not g.user.is_admin:
            flash("Admin access required.", "danger")
            return redirect(url_for("dashboard"))
        return view(*args, **kwargs)
    return wrapped


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in Config.ALLOWED_EXTENSIONS


def ensure_directories() -> None:
    for folder in (Config.UPLOAD_FOLDER, Config.VECTORSTORE_FOLDER, Config.LOGS_FOLDER, Config.BASE_DIR / "database"):
        Path(folder).mkdir(parents=True, exist_ok=True)


def format_file_size(size_bytes: int) -> str:
    if size_bytes < 1024:
        return f"{size_bytes} B"
    if size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.1f} KB"
    return f"{size_bytes / (1024 * 1024):.1f} MB"


def setup_logging() -> None:
    log_dir = Config.LOGS_FOLDER
    log_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[logging.FileHandler(log_dir / "app.log"), logging.StreamHandler()],
    )
