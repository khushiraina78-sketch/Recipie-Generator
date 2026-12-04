"""
Flask Backend  –  REST API for the Document Q&A RAG Agent / Recipe Generator.
Endpoints:
  POST /api/upload        – upload & index a document
  POST /api/ask           – Q&A via RAG
  POST /api/generate      – generate a recipe from ingredients
  GET  /api/documents     – list indexed documents
  POST /api/clear         – clear the vector store
  GET  /api/health        – health check
  GET  /                  – serve the web UI
"""
from __future__ import annotations

import os
import uuid
import logging
from pathlib import Path

from flask import (
    Flask, request, jsonify, render_template,
    send_from_directory, url_for,
)
from flask_cors import CORS
from werkzeug.utils import secure_filename

import config
from rag_engine import RAGEngine

# ─────────────────────────────────────────────────────────────────────────────
# App setup
# ─────────────────────────────────────────────────────────────────────────────

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__, template_folder="templates", static_folder="static")
app.config["SECRET_KEY"]          = config.SECRET_KEY
app.config["UPLOAD_FOLDER"]       = config.UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"]  = config.MAX_CONTENT_LENGTH
CORS(app)

# Single shared RAG engine instance
rag: RAGEngine = RAGEngine()


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def allowed_file(filename: str) -> bool:
    ext = Path(filename).suffix.lstrip(".")
    return ext.lower() in config.ALLOWED_EXTENSIONS


# ─────────────────────────────────────────────────────────────────────────────
# API routes
# ─────────────────────────────────────────────────────────────────────────────

@app.route("/api/health", methods=["GET"])
def health():
    """Health check."""
    docs = rag.list_documents()
    return jsonify({
        "status":           "ok",
        "indexed_documents": len(docs),
        "watsonx_model":    config.LLM_MODEL_ID,
    })


@app.route("/api/upload", methods=["POST"])
def upload_document():
    """
    Accept a multipart/form-data POST with field 'file'.
    Index the document and return status.
    """
    if "file" not in request.files:
        return jsonify({"status": "error", "message": "No file field in request."}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"status": "error", "message": "No file selected."}), 400

    if not allowed_file(file.filename):
        return jsonify({
            "status":  "error",
            "message": f"Unsupported file type. Allowed: {', '.join(config.ALLOWED_EXTENSIONS)}",
        }), 400

    # Save to upload folder with a unique prefix to avoid collisions
    filename = secure_filename(file.filename)
    unique_name = f"{uuid.uuid4().hex[:8]}_{filename}"
    save_path   = os.path.join(app.config["UPLOAD_FOLDER"], unique_name)
    file.save(save_path)
    logger.info("Saved upload: %s", save_path)

    result = rag.ingest(save_path)
    result["original_filename"] = filename
    return jsonify(result), (200 if result["status"] == "success" else 500)


@app.route("/api/ask", methods=["POST"])
def ask_question():
    """
    POST JSON: {"question": "..."}
    Returns: {"answer": "...", "sources": [...]}
    """
    data     = request.get_json(force=True, silent=True) or {}
    question = data.get("question", "").strip()
    if not question:
        return jsonify({"status": "error", "message": "Question cannot be empty."}), 400

    result = rag.ask(question)
    return jsonify(result)


@app.route("/api/generate", methods=["POST"])
def generate_recipe():
    """
    POST JSON: {"ingredients": ["...", ...], "preferences": "..."}
    Returns: {"answer": "...", "sources": [...]}
    """
    data        = request.get_json(force=True, silent=True) or {}
    ingredients = data.get("ingredients", [])
    preferences = data.get("preferences", "")

    if not ingredients:
        return jsonify({"status": "error", "message": "Provide at least one ingredient."}), 400

    result = rag.generate_recipe(ingredients, preferences)
    return jsonify(result)


@app.route("/api/documents", methods=["GET"])
def list_documents():
    """Return list of currently indexed document filenames."""
    docs = rag.list_documents()
    return jsonify({"documents": docs, "count": len(docs)})


@app.route("/api/clear", methods=["POST"])
def clear_documents():
    """Clear all indexed documents from the vector store."""
    result = rag.clear()
    return jsonify(result)


# ─────────────────────────────────────────────────────────────────────────────
# Web UI route
# ─────────────────────────────────────────────────────────────────────────────

@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")


@app.route("/static/<path:filename>")
def static_files(filename):
    return send_from_directory("static", filename)


# ─────────────────────────────────────────────────────────────────────────────
# Error handlers
# ─────────────────────────────────────────────────────────────────────────────

@app.errorhandler(413)
def request_entity_too_large(e):
    return jsonify({"status": "error", "message": "File too large (max 32 MB)."}), 413


@app.errorhandler(404)
def not_found(e):
    return jsonify({"status": "error", "message": "Endpoint not found."}), 404


@app.errorhandler(500)
def internal_error(e):
    return jsonify({"status": "error", "message": "Internal server error."}), 500


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=config.PORT, debug=config.DEBUG)
