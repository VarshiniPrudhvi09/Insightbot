# ============================================================
# kb.py — Knowledge Base: indexing, document search, conversation memory
#
# Two ChromaDB collections:
#   "documents"     — Pinnacle AI policy documents
#   "conversations" — past user Q&A saved for memory retrieval
#
# Flow:
#   On startup → index all .txt files from knowledge_base/ folder
#   On query   → search documents first, then conversations
#   On answer  → save Q&A to conversations for future recall
# ============================================================

import os
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from sentence_transformers import CrossEncoder
from app.core.logger import get_logger

logger = get_logger(__name__)

# Paths
_BASE = os.path.join(os.path.dirname(__file__), "..", "..", "..")
KB_DIR    = os.path.abspath(os.path.join(_BASE, "knowledge_base"))
CHROMA_DIR = os.path.abspath(os.path.join(_BASE, "chroma_db"))

# Singletons — loaded once, reused for all queries
_embeddings  = None
_docs_store  = None
_conv_store  = None
_reranker    = None


# ── Reranker ─────────────────────────────────────────────────
def _get_reranker() -> CrossEncoder:
    global _reranker
    if _reranker is None:
        logger.info("Loading reranker model (cross-encoder/ms-marco-MiniLM-L-6-v2)...")
        _reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
        logger.info("Reranker model loaded")
    return _reranker


# ── Embeddings ────────────────────────────────────────────────
def _get_embeddings() -> HuggingFaceEmbeddings:
    global _embeddings
    if _embeddings is None:
        logger.info("Loading HuggingFace embeddings model (all-MiniLM-L6-v2)...")
        _embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        logger.info("Embeddings model loaded")
    return _embeddings


# ── Document Store ────────────────────────────────────────────
def _get_docs_store() -> Chroma:
    global _docs_store
    if _docs_store is None:
        embeddings = _get_embeddings()
        docs_path  = os.path.join(CHROMA_DIR, "documents")

        if os.path.exists(docs_path) and os.listdir(docs_path):
            logger.info("Loading existing KB index from disk...")
            _docs_store = Chroma(
                persist_directory=docs_path,
                embedding_function=embeddings,
                collection_name="documents",
            )
            logger.info(f"KB index loaded — {_docs_store._collection.count()} chunks")
        else:
            _docs_store = _index_documents(embeddings, docs_path)

    return _docs_store


def _index_documents(embeddings, persist_path: str) -> Chroma:
    """Load all .md files from knowledge_base/, chunk by markdown headers, embed, and store in ChromaDB."""
    logger.info(f"Indexing knowledge base from: {KB_DIR}")

    loader = DirectoryLoader(
        KB_DIR,
        glob="*.md",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"},
    )
    docs = loader.load()
    logger.info(f"Loaded {len(docs)} documents")

    from langchain_text_splitters import MarkdownHeaderTextSplitter
    headers_to_split_on = [("#", "Header1"), ("##", "Header2")]
    md_splitter = MarkdownHeaderTextSplitter(headers_to_split_on=headers_to_split_on)

    chunks = []
    for doc in docs:
        source = doc.metadata.get("source", "")
        splits = md_splitter.split_text(doc.page_content)
        for split in splits:
            split.metadata["source"] = source
            chunks.append(split)

    logger.info(f"Split into {len(chunks)} chunks")

    os.makedirs(persist_path, exist_ok=True)
    store = Chroma.from_documents(
        chunks,
        embeddings,
        persist_directory=persist_path,
        collection_name="documents",
    )
    logger.info(f"KB indexed and saved — {len(chunks)} chunks stored")
    return store


# ── Conversation Store ────────────────────────────────────────
def _get_conv_store() -> Chroma:
    global _conv_store
    if _conv_store is None:
        embeddings = _get_embeddings()
        conv_path  = os.path.join(CHROMA_DIR, "conversations")
        os.makedirs(conv_path, exist_ok=True)
        _conv_store = Chroma(
            persist_directory=conv_path,
            embedding_function=embeddings,
            collection_name="conversations",
        )
        logger.info("Conversation memory store ready")
    return _conv_store


# ── Public API ────────────────────────────────────────────────

def search_documents(query: str, k: int = 10, threshold: float = 0.10, top_n: int = 5) -> list[tuple]:
    """
    Search KB documents with two-stage retrieval:
      Stage 1 — ChromaDB vector similarity (fast, broad)
      Stage 2 — CrossEncoder reranker (slow, precise)
    Returns top_n reranked results above threshold.
    """
    # Stage 1 — vector similarity search
    store = _get_docs_store()
    results = store.similarity_search_with_relevance_scores(query, k=k)

    for doc, score in results:
        logger.info(f"Vector score {score:.3f} — {doc.page_content[:80]!r}")

    # Filter by threshold first
    relevant = [(doc, score) for doc, score in results if score >= threshold]
    logger.info(f"KB search: {len(relevant)}/{len(results)} chunks above threshold {threshold:.2f}")

    if not relevant:
        return []

    # Stage 2 — rerank using CrossEncoder
    reranker = _get_reranker()
    pairs = [(query, doc.page_content) for doc, _ in relevant]
    rerank_scores = reranker.predict(pairs)

    # Combine docs with rerank scores and sort by rerank score (highest first)
    reranked = sorted(
        zip([doc for doc, _ in relevant], rerank_scores),
        key=lambda x: x[1],
        reverse=True,
    )

    # Log reranked order
    for doc, score in reranked[:top_n]:
        logger.info(f"Rerank score {score:.3f} — {doc.page_content[:80]!r}")

    # Return top_n as (doc, rerank_score) tuples
    logger.info(f"Reranking complete — returning top {min(top_n, len(reranked))} chunks")
    return [(doc, float(score)) for doc, score in reranked[:top_n]]


def search_conversations(query: str, k: int = 3, threshold: float = 0.50) -> list[tuple]:
    """
    Search past conversation history for relevant Q&A.
    Returns list of (Document, score) tuples where score >= threshold.
    """
    store = _get_conv_store()
    try:
        count = store._collection.count()
        if count == 0:
            return []
        results = store.similarity_search_with_relevance_scores(query, k=min(k, count))
        for doc, score in results:
            logger.info(f"Memory score {score:.3f} — {doc.page_content[:80]!r}")
        relevant = [(doc, score) for doc, score in results if score >= threshold]
        logger.info(f"Conversation search: {len(relevant)} relevant memories found (threshold {threshold})")
        return relevant
    except Exception as e:
        logger.warning(f"Conversation search failed: {e}")
        return []


def save_conversation(query: str, answer: str) -> None:
    """Save a Q&A pair to conversation memory for future recall."""
    store = _get_conv_store()
    text = f"User asked: {query}\nAnswer: {answer}"
    store.add_texts([text], metadatas=[{}])
    logger.debug(f"Saved conversation to memory: {query[:60]}...")


def reindex() -> None:
    """Force re-index all documents (call this if knowledge_base/ files change)."""
    global _docs_store
    import shutil
    import gc

    # Close and release the ChromaDB client before deleting files (Windows file lock fix)
    if _docs_store is not None:
        try:
            _docs_store._client.close()
        except Exception:
            pass
        _docs_store = None
        gc.collect()

    docs_path = os.path.join(CHROMA_DIR, "documents")
    if os.path.exists(docs_path):
        shutil.rmtree(docs_path)
        logger.info("Cleared old KB index")

    _get_docs_store()
