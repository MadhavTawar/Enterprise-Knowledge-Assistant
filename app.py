import json
import logging
import os
import uuid

from dotenv import load_dotenv
from flask import Flask, flash, g, jsonify, redirect, render_template, request, session, url_for
from werkzeug.utils import secure_filename

load_dotenv()
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

from config import Config
from database import db
from utils.auth import (
    User,
    admin_required,
    allowed_file,
    ensure_directories,
    format_file_size,
    get_current_user,
    login_required,
    login_user,
    logout_user,
    setup_logging,
)
from utils.rag_pipeline import process_document, query_rag
from utils.vector_store import delete_document_vectors, get_total_embeddings, rebuild_vectorstore

logger = logging.getLogger(__name__)


def create_app() -> Flask:
    app = Flask(__name__)
    app.config["SECRET_KEY"] = Config.SECRET_KEY
    app.config["MAX_CONTENT_LENGTH"] = Config.MAX_CONTENT_LENGTH

    ensure_directories()
    setup_logging()
    db.init_db()
    db.seed_default_users()

    @app.before_request
    def load_logged_in_user():
        g.user = get_current_user()

    @app.context_processor
    def inject_user():
        return {"auth_user": getattr(g, "user", None)}

    _register_routes(app)
    return app


def _register_routes(app: Flask):
    @app.route("/")
    def index():
        if g.user:
            return redirect(url_for("dashboard"))
        return render_template("login.html")

    @app.route("/login", methods=["GET", "POST"])
    def login():
        if g.user:
            return redirect(url_for("dashboard"))
        if request.method == "POST":
            row = db.verify_user(request.form.get("email", "").strip(), request.form.get("password", ""))
            if row:
                login_user(User(row))
                flash(f"Welcome back, {row['name']}!", "success")
                next_page = request.args.get("next")
                return redirect(next_page or url_for("dashboard"))
            flash("Invalid email or password.", "danger")
        return render_template("login.html")

    @app.route("/register", methods=["GET", "POST"])
    def register():
        if g.user:
            return redirect(url_for("dashboard"))
        if request.method == "POST":
            name = request.form.get("name", "").strip()
            email = request.form.get("email", "").strip().lower()
            password = request.form.get("password", "")
            if not all([name, email, password]):
                flash("All fields are required.", "danger")
            elif len(password) < 6:
                flash("Password must be at least 6 characters.", "danger")
            elif db.get_user_by_email(email):
                flash("An account with this email already exists.", "danger")
            else:
                db.create_user(name, email, password, "employee")
                row = db.verify_user(email, password)
                login_user(User(row))
                flash(f"Account created. Welcome, {name}!", "success")
                return redirect(url_for("dashboard"))
        return render_template("register.html")

    @app.route("/logout")
    def logout():
        logout_user()
        flash("You have been logged out.", "info")
        return redirect(url_for("login"))

    @app.route("/dashboard")
    @login_required
    def dashboard():
        documents = db.get_all_documents()
        return render_template(
            "dashboard.html",
            documents=documents,
            total_docs=len(documents),
            total_embeddings=get_total_embeddings(),
            total_queries=db.count_queries(),
            format_file_size=format_file_size,
        )

    @app.route("/upload", methods=["GET", "POST"])
    @login_required
    @admin_required
    def upload():
        if request.method == "POST":
            files = request.files.getlist("files")
            if not files or all(f.filename == "" for f in files):
                flash("No files selected.", "warning")
                return redirect(url_for("upload"))

            uploaded = 0
            for file in files:
                if file and allowed_file(file.filename):
                    original_name = secure_filename(file.filename)
                    ext = original_name.rsplit(".", 1)[1].lower()
                    stored_name = f"{uuid.uuid4().hex}.{ext}"
                    file_path = Config.UPLOAD_FOLDER / stored_name
                    file.save(str(file_path))

                    doc_id = db.create_document(
                        stored_name, original_name, ext,
                        os.path.getsize(file_path), g.user.id, "processing",
                    )
                    try:
                        chunk_count = process_document(str(file_path), ext, doc_id, original_name)
                        db.update_document(doc_id, chunk_count=chunk_count, status="indexed")
                        uploaded += 1
                    except Exception as exc:
                        db.update_document(doc_id, status="failed")
                        logger.error("Failed to process %s: %s", original_name, exc)
                        flash(f"Failed to process {original_name}: {exc}", "danger")

            if uploaded:
                flash(f"Successfully uploaded and indexed {uploaded} document(s).", "success")
            return redirect(url_for("dashboard"))
        return render_template("upload.html")

    @app.route("/documents/<int:doc_id>/delete", methods=["POST"])
    @login_required
    @admin_required
    def delete_document(doc_id):
        doc = db.delete_document(doc_id)
        if not doc:
            flash("Document not found.", "danger")
            return redirect(url_for("dashboard"))
        file_path = Config.UPLOAD_FOLDER / doc["filename"]
        if file_path.exists():
            file_path.unlink()
        delete_document_vectors(doc_id)
        flash(f"Deleted '{doc['original_name']}'.", "success")
        return redirect(url_for("dashboard"))

    @app.route("/documents/rebuild", methods=["POST"])
    @login_required
    @admin_required
    def rebuild_vectors():
        rebuild_vectorstore()
        reindexed = 0
        for doc in db.get_all_documents():
            file_path = Config.UPLOAD_FOLDER / doc["filename"]
            if not file_path.exists():
                continue
            try:
                chunk_count = process_document(str(file_path), doc["file_type"], doc["id"], doc["original_name"])
                db.update_document(doc["id"], chunk_count=chunk_count, status="indexed")
                reindexed += 1
            except Exception as exc:
                db.update_document(doc["id"], status="failed")
                logger.error("Rebuild failed for %s: %s", doc["original_name"], exc)
        flash(f"Vector database rebuilt. Re-indexed {reindexed} document(s).", "success")
        return redirect(url_for("dashboard"))

    @app.route("/chat")
    @login_required
    def chat():
        if "session_id" not in session:
            session["session_id"] = uuid.uuid4().hex
        return render_template("chat.html", session_id=session["session_id"])

    @app.route("/api/chat", methods=["POST"])
    @login_required
    def api_chat():
        data = request.get_json(silent=True) or {}
        question = (data.get("message") or "").strip()
        session_id = data.get("session_id") or session.get("session_id") or uuid.uuid4().hex
        raw_document_ids = data.get("document_ids")
        document_ids = None
        if raw_document_ids:
            try:
                document_ids = [int(d) for d in raw_document_ids]
            except (TypeError, ValueError):
                return jsonify({"error": "document_ids must be a list of integers"}), 400

        if not question:
            return jsonify({"error": "Message is required"}), 400

        history = db.get_chat_history(g.user.id, session_id)
        chat_history = [{"role": m["role"], "content": m["content"]} for m in history]

        db.save_chat_message(g.user.id, session_id, "user", question)
        result = query_rag(question, chat_history, document_ids)

        msg_id = db.save_chat_message(
            g.user.id, session_id, "assistant", result["answer"],
            sources=json.dumps(result["sources"]), confidence=result["confidence"],
        )
        db.log_query(g.user.id, question, result["topic"])

        return jsonify({
            "answer": result["answer"],
            "sources": result["sources"],
            "confidence": result["confidence"],
            "message_id": msg_id,
            "not_found": result.get("not_found", False),
        })

    @app.route("/api/chat/history")
    @login_required
    def api_chat_history():
        session_id = request.args.get("session_id", session.get("session_id"))
        if not session_id:
            return jsonify([])
        messages = db.get_chat_history(g.user.id, session_id)
        return jsonify([
            {
                "id": m["id"], "role": m["role"], "content": m["content"],
                "sources": json.loads(m["sources"]) if m["sources"] else [],
                "confidence": m["confidence"], "created_at": m["created_at"],
            }
            for m in messages
        ])

    @app.route("/api/chat/new", methods=["POST"])
    @login_required
    def api_new_chat():
        session["session_id"] = uuid.uuid4().hex
        return jsonify({"session_id": session["session_id"]})

    @app.route("/api/feedback", methods=["POST"])
    @login_required
    def api_feedback():
        data = request.get_json(silent=True) or {}
        if not data.get("message_id") or data.get("rating") not in (1, -1):
            return jsonify({"error": "Invalid feedback data"}), 400
        db.save_feedback(g.user.id, data["message_id"], data["rating"], data.get("comment", ""))
        return jsonify({"success": True})

    @app.route("/api/documents")
    @login_required
    def api_documents():
        return jsonify(db.get_indexed_documents())

    @app.route("/analytics")
    @login_required
    @admin_required
    def analytics():
        return render_template(
            "analytics.html",
            total_docs=db.count_documents(),
            total_embeddings=get_total_embeddings(),
            total_queries=db.count_queries(),
            total_users=db.count_users(),
            total_feedback=db.count_feedback(),
            positive_feedback=db.count_feedback(positive_only=True),
            top_topics=db.get_top_topics(),
            daily_stats=db.get_daily_stats(),
        )

    @app.route("/users", methods=["GET", "POST"])
    @login_required
    @admin_required
    def manage_users():
        if request.method == "POST":
            name = request.form.get("name", "").strip()
            email = request.form.get("email", "").strip()
            password = request.form.get("password", "")
            role = request.form.get("role", "employee")
            if not all([name, email, password]):
                flash("All fields are required.", "danger")
            elif db.get_user_by_email(email):
                flash("Email already exists.", "danger")
            else:
                db.create_user(name, email, password, role)
                flash(f"User '{name}' created.", "success")
        return render_template("users.html", users=db.get_all_users())

    @app.route("/users/<int:user_id>/delete", methods=["POST"])
    @login_required
    @admin_required
    def delete_user(user_id):
        if user_id == g.user.id:
            flash("You cannot delete your own account.", "danger")
        else:
            user = db.get_user_by_id(user_id)
            if user:
                db.delete_user(user_id)
                flash(f"User '{user['name']}' deleted.", "success")
        return redirect(url_for("manage_users"))


app = create_app()

if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
