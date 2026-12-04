"""
Streamlit UI  –  Document Q&A RAG Agent for Recipe Generator
Communicates with the Flask backend REST API.
Run:  streamlit run streamlit_app.py
"""
from __future__ import annotations

import os
import io
import requests
import streamlit as st
from pathlib import Path

# ─────────────────────────────────────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────────────────────────────────────
FLASK_URL = os.environ.get("FLASK_API_URL", "http://127.0.0.1:5000")

# ─────────────────────────────────────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="🍽️ Recipe RAG Agent",
    page_icon="🍽️",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        "Get Help":    "https://www.ibm.com/watsonx",
        "About":       "Document Q&A RAG Agent for Recipe Generation powered by IBM WatsonX AI",
    },
)

# ─────────────────────────────────────────────────────────────────────────────
# Custom CSS
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* Global background */
.stApp { background-color: #0f1117; }

/* Sidebar */
[data-testid="stSidebar"] {
    background: #161b27 !important;
    border-right: 1px solid #2a3245;
}

/* Headers */
h1, h2, h3 { font-family: 'Inter', sans-serif !important; }

/* Primary buttons */
.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #f97316, #fb923c) !important;
    border: none !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
    color: white !important;
}

/* Chat message styling */
.chat-user {
    background: rgba(249,115,22,.15);
    border: 1px solid rgba(249,115,22,.35);
    border-radius: 12px;
    padding: .7rem 1rem;
    margin: .4rem 0;
    font-size: .85rem;
}
.chat-bot {
    background: #1e2535;
    border: 1px solid #2a3245;
    border-radius: 12px;
    padding: .7rem 1rem;
    margin: .4rem 0;
    font-size: .85rem;
}
.source-box {
    background: #0f1117;
    border: 1px solid #2a3245;
    border-radius: 8px;
    padding: .5rem .8rem;
    font-size: .75rem;
    color: #8b92a5;
    margin-top: .3rem;
}
.status-ok  { color: #22c55e; font-weight: 600; }
.status-err { color: #ef4444; font-weight: 600; }

/* Recipe output */
.recipe-card {
    background: #1e2535;
    border: 1px solid #f97316;
    border-radius: 12px;
    padding: 1.2rem;
    white-space: pre-wrap;
    font-size: .84rem;
    line-height: 1.75;
}

/* Upload area */
[data-testid="stFileUploaderDropzone"] {
    background: #161b27 !important;
    border: 2px dashed #2a3245 !important;
    border-radius: 10px !important;
}

/* Tag pills */
.ing-tag {
    display:inline-block;
    background:rgba(249,115,22,.2);
    border:1px solid rgba(249,115,22,.4);
    color:#fb923c;
    padding:.15rem .5rem;
    border-radius:20px;
    font-size:.75rem;
    margin:.15rem;
}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# API helpers
# ─────────────────────────────────────────────────────────────────────────────

def api_health():
    try:
        r = requests.get(f"{FLASK_URL}/api/health", timeout=5)
        return r.json()
    except Exception as e:
        return {"status": "error", "message": str(e)}


def api_upload(file_obj) -> dict:
    try:
        files = {"file": (file_obj.name, file_obj.getvalue(), file_obj.type)}
        r = requests.post(f"{FLASK_URL}/api/upload", files=files, timeout=120)
        return r.json()
    except Exception as e:
        return {"status": "error", "message": str(e)}


def api_ask(question: str) -> dict:
    try:
        r = requests.post(
            f"{FLASK_URL}/api/ask",
            json={"question": question},
            timeout=120,
        )
        return r.json()
    except Exception as e:
        return {"answer": f"Error: {e}", "sources": []}


def api_generate(ingredients: list, preferences: str = "") -> dict:
    try:
        r = requests.post(
            f"{FLASK_URL}/api/generate",
            json={"ingredients": ingredients, "preferences": preferences},
            timeout=180,
        )
        return r.json()
    except Exception as e:
        return {"answer": f"Error: {e}", "sources": []}


def api_documents() -> dict:
    try:
        r = requests.get(f"{FLASK_URL}/api/documents", timeout=10)
        return r.json()
    except Exception as e:
        return {"documents": [], "count": 0}


def api_clear() -> dict:
    try:
        r = requests.post(f"{FLASK_URL}/api/clear", timeout=30)
        return r.json()
    except Exception as e:
        return {"status": "error", "message": str(e)}


# ─────────────────────────────────────────────────────────────────────────────
# Session state initialisation
# ─────────────────────────────────────────────────────────────────────────────
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "ingredients" not in st.session_state:
    st.session_state.ingredients = []
if "recipe_result" not in st.session_state:
    st.session_state.recipe_result = None


# ─────────────────────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="text-align:center;padding:1rem 0 .5rem;">
      <div style="font-size:2.5rem;">🍽️</div>
      <div style="font-size:1.1rem;font-weight:700;color:#f97316;">Recipe RAG Agent</div>
      <div style="font-size:.7rem;color:#8b92a5;letter-spacing:.08em;text-transform:uppercase;margin-top:.2rem;">
        Powered by IBM WatsonX AI
      </div>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    # ── Health status ─────────────────────────────────────────────────────
    with st.expander("🟢 Server Status", expanded=True):
        if st.button("🔄 Check Status", use_container_width=True):
            h = api_health()
            if h.get("status") == "ok":
                st.success(f"**Online** · {h.get('indexed_documents', 0)} docs indexed")
                st.caption(f"Model: `{h.get('watsonx_model','')}`")
            else:
                st.error("Server offline or unreachable.")

    st.divider()

    # ── Document upload ───────────────────────────────────────────────────
    st.markdown("#### 📂 Upload Documents")
    uploaded_files = st.file_uploader(
        "Drop PDF, TXT, DOCX, XLSX, CSV or MD files",
        type=["pdf", "txt", "docx", "xlsx", "csv", "md"],
        accept_multiple_files=True,
        label_visibility="collapsed",
    )

    if uploaded_files:
        if st.button("⬆️ Index All Uploaded Files", type="primary", use_container_width=True):
            progress = st.progress(0)
            for i, f in enumerate(uploaded_files):
                with st.spinner(f"Indexing {f.name}…"):
                    result = api_upload(f)
                if result.get("status") == "success":
                    st.success(f"✅ {f.name} → {result.get('chunks',0)} chunks")
                else:
                    st.error(f"❌ {f.name}: {result.get('message','Unknown error')}")
                progress.progress((i + 1) / len(uploaded_files))
            progress.empty()
            st.rerun()

    st.divider()

    # ── Indexed documents ─────────────────────────────────────────────────
    st.markdown("#### 📚 Indexed Documents")
    docs_data = api_documents()
    if docs_data["count"] == 0:
        st.caption("No documents indexed yet.")
    else:
        for doc in docs_data["documents"]:
            st.markdown(f"📄 `{doc}`")
        st.caption(f"Total: {docs_data['count']} document(s)")

        if st.button("🗑️ Clear All Documents", use_container_width=True):
            if st.session_state.get("confirm_clear"):
                result = api_clear()
                st.success(result.get("message", "Cleared."))
                st.session_state.confirm_clear = False
                st.rerun()
            else:
                st.session_state.confirm_clear = True
                st.warning("Click again to confirm deletion.")

    st.divider()
    st.markdown("""
    <div style="font-size:.68rem;color:#8b92a5;text-align:center;line-height:1.6;">
      IBM WatsonX · LangChain · ChromaDB<br>
      Flask · Streamlit · Sentence Transformers
    </div>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# Main area header
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<div style="border-bottom:1px solid #2a3245;padding-bottom:1rem;margin-bottom:1rem;">
  <h1 style="font-size:1.6rem;margin:0;color:#f97316;">
    🍽️ Document Q&amp;A RAG Agent — Recipe Generator
  </h1>
  <p style="color:#8b92a5;font-size:.82rem;margin:.3rem 0 0;">
    Upload culinary documents, then ask questions or generate recipes using IBM WatsonX AI + RAG.
  </p>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# Tabs
# ─────────────────────────────────────────────────────────────────────────────
tab_qa, tab_recipe, tab_about = st.tabs(["💬 Document Q&A", "✨ Recipe Generator", "ℹ️ About"])


# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — Document Q&A
# ══════════════════════════════════════════════════════════════════════════════
with tab_qa:
    st.markdown("### 💬 Ask Questions About Your Recipe Documents")

    # Suggested prompts
    col1, col2, col3, col4 = st.columns(4)
    suggestions = [
        ("🍗 Chicken & garlic", "What recipes can I make with chicken and garlic?"),
        ("🥗 Vegetarian",       "List all vegetarian recipes in the documents."),
        ("🥐 Breakfast idea",   "Suggest a healthy breakfast recipe."),
        ("🍝 Best pasta",       "What is the best pasta recipe in the document?"),
    ]
    for col, (label, prompt) in zip([col1, col2, col3, col4], suggestions):
        with col:
            if st.button(label, use_container_width=True, key=f"sugg_{label}"):
                st.session_state.suggested_prompt = prompt

    st.markdown("")

    # Chat display
    chat_container = st.container()
    with chat_container:
        if not st.session_state.chat_history:
            st.info(
                "👋 Hello! I'm your **Recipe RAG Agent**, powered by IBM WatsonX AI.\n\n"
                "Upload recipe documents on the left, then ask anything — from "
                "*'what recipes use chicken?'* to *'give me a 30-minute pasta dish'*. 🍳"
            )
        for msg in st.session_state.chat_history:
            if msg["role"] == "user":
                st.markdown(
                    f'<div class="chat-user">👤 <strong>You:</strong><br>{msg["content"]}</div>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f'<div class="chat-bot">🤖 <strong>WatsonX:</strong><br>{msg["content"]}</div>',
                    unsafe_allow_html=True,
                )
                if msg.get("sources"):
                    with st.expander(f"📚 {len(msg['sources'])} source(s)"):
                        for src in msg["sources"]:
                            st.markdown(
                                f'<div class="source-box">📄 <b>{src["file"]}</b>'
                                f'{"  ·  p." + str(src["page"]) if src["page"] != "" else ""}'
                                f'<br><i>{src["excerpt"]}</i></div>',
                                unsafe_allow_html=True,
                            )

    # Question input
    default_q = st.session_state.pop("suggested_prompt", "")
    with st.form("qa_form", clear_on_submit=True):
        question = st.text_area(
            "Your question",
            value=default_q,
            placeholder="e.g. What is a good pasta recipe with mushrooms?",
            height=80,
            label_visibility="collapsed",
        )
        col_send, col_clear = st.columns([3, 1])
        with col_send:
            submitted = st.form_submit_button("📤 Send", type="primary", use_container_width=True)
        with col_clear:
            if st.form_submit_button("🧹 Clear", use_container_width=True):
                st.session_state.chat_history = []
                st.rerun()

    if submitted and question.strip():
        st.session_state.chat_history.append({"role": "user", "content": question})
        with st.spinner("🤔 WatsonX is thinking…"):
            result = api_ask(question)
        st.session_state.chat_history.append({
            "role":    "bot",
            "content": result.get("answer", "No answer returned."),
            "sources": result.get("sources", []),
        })
        st.rerun()


# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — Recipe Generator
# ══════════════════════════════════════════════════════════════════════════════
with tab_recipe:
    st.markdown("### ✨ AI-Powered Recipe Generator")
    st.caption("Enter ingredients you have on hand and let WatsonX AI craft a detailed recipe — informed by your uploaded documents.")

    col_left, col_right = st.columns([1, 1], gap="large")

    with col_left:
        st.markdown("#### 🥕 Ingredients")

        # Add ingredient
        new_ingr = st.text_input(
            "Type an ingredient and press Add",
            placeholder="e.g. chicken, garlic, tomatoes…",
            label_visibility="collapsed",
            key="ingr_text",
        )
        c1, c2 = st.columns([2, 1])
        with c1:
            if st.button("➕ Add Ingredient", use_container_width=True):
                val = new_ingr.strip().strip(",")
                if val and val not in st.session_state.ingredients:
                    st.session_state.ingredients.append(val)
                    st.rerun()
        with c2:
            if st.button("🗑️ Clear All", use_container_width=True):
                st.session_state.ingredients = []
                st.rerun()

        # Display current tags
        if st.session_state.ingredients:
            tags_html = " ".join(f'<span class="ing-tag">{i}</span>' for i in st.session_state.ingredients)
            st.markdown(f'<div style="margin:.5rem 0;">{tags_html}</div>', unsafe_allow_html=True)

            # Allow removing individual ingredients
            to_remove = st.selectbox(
                "Remove an ingredient",
                ["— select to remove —"] + st.session_state.ingredients,
                label_visibility="collapsed",
            )
            if to_remove != "— select to remove —":
                st.session_state.ingredients.remove(to_remove)
                st.rerun()
        else:
            st.caption("No ingredients added yet.")

        st.markdown("#### ⚙️ Preferences")
        preferences = st.text_input(
            "Dietary preferences / restrictions",
            placeholder="e.g. gluten-free, vegan, low-carb, nut allergy…",
            label_visibility="collapsed",
        )

        st.markdown("")
        generate_clicked = st.button(
            "🪄 Generate Recipe",
            type="primary",
            use_container_width=True,
            disabled=len(st.session_state.ingredients) == 0,
        )

    with col_right:
        st.markdown("#### 🍳 Generated Recipe")
        if generate_clicked:
            if not st.session_state.ingredients:
                st.warning("Add at least one ingredient first.")
            else:
                with st.spinner("🔮 WatsonX AI is crafting your recipe…"):
                    result = api_generate(st.session_state.ingredients, preferences)
                st.session_state.recipe_result = result

        if st.session_state.recipe_result:
            r = st.session_state.recipe_result
            st.markdown(
                f'<div class="recipe-card">{r.get("answer","No recipe generated.")}</div>',
                unsafe_allow_html=True,
            )
            if r.get("sources"):
                with st.expander(f"📚 {len(r['sources'])} document source(s)"):
                    for src in r["sources"]:
                        st.markdown(
                            f'<div class="source-box">📄 <b>{src["file"]}</b>'
                            f'{"  ·  p." + str(src["page"]) if src["page"] != "" else ""}'
                            f'<br><i>{src["excerpt"]}</i></div>',
                            unsafe_allow_html=True,
                        )
        else:
            st.markdown(
                '<div class="recipe-card" style="color:#8b92a5;text-align:center;padding:2rem;">'
                '🍽️ Your recipe will appear here…<br>'
                '<span style="font-size:.75rem;">Add ingredients and click Generate Recipe</span>'
                '</div>',
                unsafe_allow_html=True,
            )


# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — About
# ══════════════════════════════════════════════════════════════════════════════
with tab_about:
    st.markdown("### ℹ️ About This Application")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
**🤖 Document Q&A RAG Agent — Recipe Generator**

This application uses **Retrieval-Augmented Generation (RAG)** to answer questions
and generate recipes based on documents you upload.

---

**How it works:**
1. 📂 Upload culinary documents (PDF, DOCX, TXT, etc.)
2. 🧠 Documents are split into chunks and embedded using Sentence Transformers
3. 💾 Embeddings are stored in a local ChromaDB vector store
4. ❓ When you ask a question, relevant chunks are retrieved
5. 🤖 IBM WatsonX AI (`granite-13b-chat-v2`) generates an answer using the retrieved context

---

**Supported file types:**
- 📄 PDF — recipe books, printed menus
- 📝 TXT / MD — plain text recipe collections
- 📊 DOCX — Word documents
- 📈 XLSX / CSV — ingredient spreadsheets
        """)

    with col2:
        st.markdown("""
**🛠️ Technology Stack**

| Component       | Technology                        |
|-----------------|-----------------------------------|
| LLM             | IBM WatsonX (Granite 13B Chat v2) |
| Embeddings      | sentence-transformers/all-MiniLM  |
| Vector Store    | ChromaDB (local persistence)      |
| RAG Framework   | LangChain                         |
| Backend API     | Flask + Flask-CORS                |
| Frontend (this) | Streamlit                         |
| Web UI          | Custom HTML/CSS/JS                |

---

**⚙️ Configuration**

| Setting        | Value                             |
|----------------|-----------------------------------|
| WatsonX URL    | `https://us-south.ml.cloud.ibm.com` |
| Chunk Size     | 800 tokens                        |
| Chunk Overlap  | 150 tokens                        |
| Top-K Retrieval| 5 documents                       |
| Max Tokens     | 1024                              |
        """)

    st.divider()
    st.markdown("""
<div style="text-align:center;color:#8b92a5;font-size:.78rem;padding:1rem 0;">
  🍽️ Recipe RAG Agent &nbsp;|&nbsp; Powered by IBM WatsonX AI &nbsp;|&nbsp;
  Flask + Streamlit + LangChain + ChromaDB + Sentence Transformers
</div>
""", unsafe_allow_html=True)
