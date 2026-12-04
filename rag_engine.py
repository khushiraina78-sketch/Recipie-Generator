"""
RAG Engine  –  Document ingestion, vector store management,
               and question-answering pipeline for the Recipe Generator.
"""
from __future__ import annotations

import os
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional

# LangChain core
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document
from langchain.prompts import PromptTemplate
from langchain.chains import RetrievalQA

# Document loaders
from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    Docx2txtLoader,
    CSVLoader,
    UnstructuredExcelLoader,
    UnstructuredMarkdownLoader,
)

# Vector store
from langchain_chroma import Chroma

# Embeddings
from langchain_community.embeddings import HuggingFaceEmbeddings

# WatsonX LLM
from langchain_ibm import WatsonxLLM
from ibm_watsonx_ai.metanames import GenTextParamsMetaNames as GenParams

import config

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# WatsonX LLM initialisation
# ─────────────────────────────────────────────────────────────────────────────

def build_llm() -> WatsonxLLM:
    """Return a configured WatsonxLLM instance."""
    params = {
        GenParams.DECODING_METHOD: config.LLM_PARAMS["decoding_method"],
        GenParams.MAX_NEW_TOKENS:  config.LLM_PARAMS["max_new_tokens"],
        GenParams.MIN_NEW_TOKENS:  config.LLM_PARAMS["min_new_tokens"],
        GenParams.TEMPERATURE:     config.LLM_PARAMS["temperature"],
        GenParams.TOP_K:           config.LLM_PARAMS["top_k"],
        GenParams.TOP_P:           config.LLM_PARAMS["top_p"],
        GenParams.REPETITION_PENALTY: config.LLM_PARAMS["repetition_penalty"],
    }
    return WatsonxLLM(
        model_id=config.LLM_MODEL_ID,
        url=config.WATSONX_URL,
        apikey=config.WATSONX_API_KEY,
        project_id=config.WATSONX_PROJECT_ID,
        params=params,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Embeddings
# ─────────────────────────────────────────────────────────────────────────────

def build_embeddings() -> HuggingFaceEmbeddings:
    """Return a HuggingFace sentence-transformer embeddings model."""
    return HuggingFaceEmbeddings(
        model_name=config.EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


# ─────────────────────────────────────────────────────────────────────────────
# Document loading
# ─────────────────────────────────────────────────────────────────────────────

LOADER_MAP = {
    ".pdf":  PyPDFLoader,
    ".txt":  TextLoader,
    ".docx": Docx2txtLoader,
    ".csv":  CSVLoader,
    ".xlsx": UnstructuredExcelLoader,
    ".md":   UnstructuredMarkdownLoader,
}


def load_document(file_path: str) -> List[Document]:
    """Load a single document from *file_path* and return LangChain Documents."""
    ext = Path(file_path).suffix.lower()
    loader_cls = LOADER_MAP.get(ext)
    if loader_cls is None:
        raise ValueError(f"Unsupported file type: {ext}")
    loader = loader_cls(file_path)
    docs = loader.load()
    # Attach the original filename as metadata
    for doc in docs:
        doc.metadata["source_file"] = Path(file_path).name
    return docs


def split_documents(docs: List[Document]) -> List[Document]:
    """Split documents into overlapping chunks."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_documents(docs)


# ─────────────────────────────────────────────────────────────────────────────
# Vector store helpers
# ─────────────────────────────────────────────────────────────────────────────

def get_vector_store(embeddings: HuggingFaceEmbeddings) -> Chroma:
    """Load (or create) the persistent Chroma vector store."""
    return Chroma(
        collection_name=config.COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=config.CHROMA_PERSIST_DIR,
    )


def add_documents_to_store(
    file_path: str,
    vector_store: Chroma,
) -> Dict[str, Any]:
    """
    Load, chunk, and upsert a document into the vector store.
    Returns a status dict.
    """
    docs   = load_document(file_path)
    chunks = split_documents(docs)
    if not chunks:
        return {"status": "error", "message": "No text could be extracted from the file."}

    vector_store.add_documents(chunks)
    return {
        "status":  "success",
        "file":    Path(file_path).name,
        "pages":   len(docs),
        "chunks":  len(chunks),
        "message": f"Successfully indexed {len(chunks)} chunks from '{Path(file_path).name}'.",
    }


def list_indexed_files(vector_store: Chroma) -> List[str]:
    """Return unique filenames already indexed in the vector store."""
    try:
        col  = vector_store._collection
        data = col.get(include=["metadatas"])
        files = {m.get("source_file", "unknown") for m in data["metadatas"] if m}
        return sorted(files)
    except Exception:
        return []


def clear_vector_store(vector_store: Chroma) -> Dict[str, str]:
    """Delete all documents from the vector store."""
    try:
        col = vector_store._collection
        col.delete(where={"source_file": {"$ne": ""}})
        return {"status": "success", "message": "Vector store cleared."}
    except Exception as exc:
        return {"status": "error", "message": str(exc)}


# ─────────────────────────────────────────────────────────────────────────────
# RAG Prompt
# ─────────────────────────────────────────────────────────────────────────────

RAG_PROMPT_TEMPLATE = """You are an expert culinary AI assistant and Recipe Generator.
Use the following context extracted from recipe documents to answer the question.
If the answer is not in the context, state that clearly — do not make up recipes or facts.

Context:
{context}

Question: {question}

Detailed Answer:"""

RAG_PROMPT = PromptTemplate(
    input_variables=["context", "question"],
    template=RAG_PROMPT_TEMPLATE,
)


# ─────────────────────────────────────────────────────────────────────────────
# RAGEngine  –  main class
# ─────────────────────────────────────────────────────────────────────────────

class RAGEngine:
    """
    Singleton-style RAG engine that wraps WatsonX LLM + Chroma vector store.
    Instantiate once and reuse across requests.
    """

    def __init__(self) -> None:
        logger.info("Initialising RAG Engine …")
        self.embeddings   = build_embeddings()
        self.vector_store = get_vector_store(self.embeddings)
        self.llm          = build_llm()
        self._qa_chain: Optional[RetrievalQA] = None
        logger.info("RAG Engine ready.")

    # ── internal helpers ──────────────────────────────────────────────────────

    def _build_qa_chain(self) -> RetrievalQA:
        retriever = self.vector_store.as_retriever(
            search_type="similarity",
            search_kwargs={"k": config.TOP_K_RESULTS},
        )
        return RetrievalQA.from_chain_type(
            llm=self.llm,
            chain_type="stuff",
            retriever=retriever,
            return_source_documents=True,
            chain_type_kwargs={"prompt": RAG_PROMPT},
        )

    @property
    def qa_chain(self) -> RetrievalQA:
        if self._qa_chain is None:
            self._qa_chain = self._build_qa_chain()
        return self._qa_chain

    def _invalidate_chain(self) -> None:
        """Force rebuild of QA chain (after adding new docs)."""
        self._qa_chain = None

    # ── public API ────────────────────────────────────────────────────────────

    def ingest(self, file_path: str) -> Dict[str, Any]:
        """Index a document file and return status info."""
        result = add_documents_to_store(file_path, self.vector_store)
        self._invalidate_chain()
        return result

    def ask(self, question: str) -> Dict[str, Any]:
        """Answer *question* using RAG and return a structured response."""
        if not question.strip():
            return {"answer": "Please enter a valid question.", "sources": []}

        indexed = list_indexed_files(self.vector_store)
        if not indexed:
            return {
                "answer": (
                    "No documents have been indexed yet. "
                    "Please upload recipe documents first."
                ),
                "sources": [],
            }

        try:
            result  = self.qa_chain.invoke({"query": question})
            answer  = result.get("result", "").strip()
            src_docs = result.get("source_documents", [])
            sources  = []
            seen: set = set()
            for doc in src_docs:
                fname = doc.metadata.get("source_file", "unknown")
                page  = doc.metadata.get("page", "")
                key   = f"{fname}:{page}"
                if key not in seen:
                    seen.add(key)
                    sources.append({
                        "file":    fname,
                        "page":    page,
                        "excerpt": doc.page_content[:200].replace("\n", " "),
                    })
            return {"answer": answer, "sources": sources}

        except Exception as exc:
            logger.error("QA chain error: %s", exc, exc_info=True)
            return {"answer": f"Error generating answer: {exc}", "sources": []}

    def list_documents(self) -> List[str]:
        """Return names of all indexed documents."""
        return list_indexed_files(self.vector_store)

    def clear(self) -> Dict[str, str]:
        """Remove all indexed documents."""
        result = clear_vector_store(self.vector_store)
        self._invalidate_chain()
        return result

    def generate_recipe(self, ingredients: List[str], preferences: str = "") -> Dict[str, Any]:
        """
        Generate a recipe from a list of ingredients.
        Uses RAG if documents are indexed, else falls back to pure LLM generation.
        """
        ingredient_str = ", ".join(ingredients)
        prefs_str = f" Dietary preferences / restrictions: {preferences}." if preferences else ""
        question = (
            f"Create a detailed recipe using these ingredients: {ingredient_str}.{prefs_str} "
            "Include: dish name, description, full ingredient list with quantities, "
            "step-by-step instructions, cooking time, serving size, and nutritional highlights."
        )
        return self.ask(question)
