"""
Configuration for Document Q&A RAG Agent - Recipe Generator
"""
import os

# ─── WatsonX Credentials ──────────────────────────────────────────────────────
WATSONX_API_KEY    = os.environ.get("WATSONX_API_KEY",    "JZCM4vYPxEE38cQBLmdcM0PEDClIntzF35A0wlEAwkAY")
WATSONX_PROJECT_ID = os.environ.get("WATSONX_PROJECT_ID", "d0e7bc87-1e1d-4336-9b95-b016ef3b37a7")
WATSONX_URL        = os.environ.get("WATSONX_URL",        "https://us-south.ml.cloud.ibm.com")

# ─── LLM Model ───────────────────────────────────────────────────────────────
LLM_MODEL_ID = "ibm/granite-13b-chat-v2"

# LLM Generation Parameters
LLM_PARAMS = {
    "decoding_method": "greedy",
    "max_new_tokens": 1024,
    "min_new_tokens": 10,
    "temperature": 0.7,
    "top_k": 50,
    "top_p": 0.95,
    "repetition_penalty": 1.1,
}

# ─── Embeddings ───────────────────────────────────────────────────────────────
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# ─── Vector Store ─────────────────────────────────────────────────────────────
CHROMA_PERSIST_DIR = os.path.join(os.path.dirname(__file__), "chroma_db")
COLLECTION_NAME    = "recipe_documents"

# ─── Document Processing ──────────────────────────────────────────────────────
CHUNK_SIZE    = 800
CHUNK_OVERLAP = 150
TOP_K_RESULTS = 5

# ─── File Upload ──────────────────────────────────────────────────────────────
UPLOAD_FOLDER   = os.path.join(os.path.dirname(__file__), "uploads")
ALLOWED_EXTENSIONS = {"pdf", "txt", "docx", "xlsx", "csv", "md"}
MAX_CONTENT_LENGTH = 32 * 1024 * 1024   # 32 MB

# ─── Flask ────────────────────────────────────────────────────────────────────
SECRET_KEY = os.environ.get("SECRET_KEY", "recipe-rag-secret-2024")
DEBUG      = os.environ.get("FLASK_DEBUG", "false").lower() == "true"
PORT       = int(os.environ.get("PORT", 5000))

# ─── Streamlit ────────────────────────────────────────────────────────────────
FLASK_API_URL = os.environ.get("FLASK_API_URL", f"http://127.0.0.1:{PORT}")

# ─── System Prompt ───────────────────────────────────────────────────────────
SYSTEM_PROMPT = """You are an expert culinary AI assistant and Recipe Generator.
Your role is to answer questions about recipes, cooking techniques, ingredients,
and meal planning based on the uploaded recipe documents. When generating or
explaining recipes, always be specific about quantities, cooking times, and steps.
If the context does not contain enough information, say so clearly rather than guessing.
Always be helpful, friendly, and food-enthusiastic!"""

# Ensure required directories exist
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(CHROMA_PERSIST_DIR, exist_ok=True)
