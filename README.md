# 🍽️ Recipe RAG Agent — Document Q&A powered by IBM WatsonX AI

A full-stack **Retrieval-Augmented Generation (RAG)** application that lets you upload culinary documents and ask questions or generate recipes using **IBM WatsonX AI** (Granite 13B), **LangChain**, and **ChromaDB**.

---

## 🗂️ Project Structure

```
recipe-rag-agent/
│
├── app.py               # Flask REST API backend
├── rag_engine.py        # RAG pipeline (ingest, embed, retrieve, generate)
├── streamlit_app.py     # Streamlit web UI (calls Flask API)
├── config.py            # Centralised configuration & credentials
├── run.py               # Convenience launcher (Flask + Streamlit)
├── requirements.txt     # Python dependencies
│
├── templates/
│   └── index.html       # Flask web UI (HTML/CSS/JS — dark theme)
│
├── uploads/             # Uploaded files (auto-created)
└── chroma_db/           # Vector store persistence (auto-created)
```

---

## 🚀 Quick Start

### 1. Create & activate a virtual environment
```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Launch (both services at once)
```bash
python run.py
```

| Interface       | URL                          |
|-----------------|------------------------------|
| Flask Web UI    | http://127.0.0.1:5000        |
| Streamlit UI    | http://127.0.0.1:8501        |
| Flask REST API  | http://127.0.0.1:5000/api/   |

### 4. Launch individually
```bash
# Flask backend only
python app.py

# Streamlit only (requires Flask to be running)
streamlit run streamlit_app.py
```

---

## 🔌 REST API Reference

| Method | Endpoint           | Description                              |
|--------|--------------------|------------------------------------------|
| GET    | `/api/health`      | Health check + indexed document count    |
| POST   | `/api/upload`      | Upload & index a document (multipart)    |
| POST   | `/api/ask`         | Q&A — `{"question": "..."}`              |
| POST   | `/api/generate`    | Recipe gen — `{"ingredients": [...], "preferences": "..."}` |
| GET    | `/api/documents`   | List indexed documents                   |
| POST   | `/api/clear`       | Remove all indexed documents             |

---

## ⚙️ Configuration (`config.py`)

| Setting             | Default / Value                              |
|---------------------|----------------------------------------------|
| `WATSONX_URL`       | `https://us-south.ml.cloud.ibm.com`          |
| `WATSONX_API_KEY`   | *(set in config.py or env var)*              |
| `WATSONX_PROJECT_ID`| *(set in config.py or env var)*              |
| `LLM_MODEL_ID`      | `ibm/granite-13b-chat-v2`                    |
| `EMBEDDING_MODEL`   | `sentence-transformers/all-MiniLM-L6-v2`     |
| `CHUNK_SIZE`        | 800 tokens                                   |
| `CHUNK_OVERLAP`     | 150 tokens                                   |
| `TOP_K_RESULTS`     | 5                                            |
| `MAX_NEW_TOKENS`    | 1024                                         |

Override any setting with environment variables of the same name.

---

## 📄 Supported Document Types

| Extension | Format                    |
|-----------|---------------------------|
| `.pdf`    | PDF recipe books          |
| `.txt`    | Plain text recipes        |
| `.docx`   | Word documents            |
| `.xlsx`   | Excel ingredient sheets   |
| `.csv`    | CSV data                  |
| `.md`     | Markdown recipe files     |

---

## 🛠️ Tech Stack

- **LLM**: IBM WatsonX AI — `ibm/granite-13b-chat-v2`
- **RAG**: LangChain (`RetrievalQA` + `stuff` chain)
- **Embeddings**: `sentence-transformers/all-MiniLM-L6-v2` (HuggingFace)
- **Vector Store**: ChromaDB (local persistent store)
- **Backend**: Flask 3 + Flask-CORS
- **Frontend**: Streamlit 1.35 + custom HTML/CSS/JS dark-theme UI
- **Document parsing**: PyPDF, python-docx, unstructured, CSVLoader

---

## 🔐 Credentials

Credentials are pre-configured in `config.py`. To override without editing the file, set these environment variables before launching:

```bash
set WATSONX_API_KEY=your-api-key
set WATSONX_PROJECT_ID=your-project-id
set WATSONX_URL=https://us-south.ml.cloud.ibm.com
```

---

## 📝 License

MIT
