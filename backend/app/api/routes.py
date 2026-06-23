# ============================================================
# routes.py — API route definitions
#
# This file defines the HTTP endpoints the frontend calls:
#   POST /api/query  — accepts a user question, returns an answer + citations
#   GET  /api/health — confirms the server is running
#
# Flow:
#   Frontend sends query → routes.py receives it → calls builder.py
#   → builder.py searches + summarizes → routes.py returns answer + citations
# ============================================================

import os
from fastapi import APIRouter, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field
from app.agent.builder import run_query as agent_run_query
from app.agent.kb import reindex
from app.core.logger import get_logger

KB_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "knowledge_base"))

router = APIRouter()
logger = get_logger(__name__)


# Single history message
class HistoryMessage(BaseModel):
    role: str        # "user" or "assistant"
    content: str

# Request model — defines what the frontend must send
class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, description="The natural-language question to ask the agent")
    history: list[HistoryMessage] = []
    force_route: str | None = None  # "KB", "WEB", or "CHAT" — set when user manually picks a source


# Citation model — a single source with title and URL
class Citation(BaseModel):
    title: str
    url: str


# Evaluation scores model
class EvaluationScores(BaseModel):
    # Search query scores
    accuracy: int | None = None
    relevance: int | None = None
    completeness: int | None = None
    faithfulness: int | None = None
    # Chat query scores
    tone: int | None = None
    helpfulness: int | None = None
    clarity: int | None = None
    # Common
    feedback: str | None = None


# Single log entry
class LogEntry(BaseModel):
    type: str
    message: str

# Response model — answer + citations + evaluation + logs + source
class QueryResponse(BaseModel):
    query: str
    answer: str
    citations: list[Citation] = []
    evaluation: EvaluationScores | None = None
    logs: list[LogEntry] = []
    source: str = "Web Search"


@router.post("/query", response_model=QueryResponse)
async def handle_query(request: QueryRequest):
    """
    Main endpoint — receives the user query, runs the agent, returns answer + citations.

    POST /api/query
    Body:     { "query": "What is quantum computing?" }
    Response: { "query": "...", "answer": "...", "citations": [...] }
    """
    logger.info(f"Incoming query: {request.query!r}")

    try:
        # Pass the query to the agent (search + summarize)
        history = [{"role": m.role, "content": m.content} for m in request.history]
        result = agent_run_query(request.query, history, force_route=request.force_route)
        logger.info("Query handled successfully")
        return QueryResponse(
            query=request.query,
            answer=result["answer"],
            citations=result["citations"],
            evaluation=result.get("evaluation"),
            logs=result.get("logs", []),
            source=result.get("source", "Web Search"),
        )

    except Exception as e:
        logger.error(f"Agent error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Agent error: {str(e)}")


@router.get("/documents/{filename}", response_class=HTMLResponse)
async def serve_document(filename: str):
    """Serve a KB document as a readable HTML page."""
    # Security: only allow .txt files, no path traversal
    if not (filename.endswith(".txt") or filename.endswith(".md")) or "/" in filename or "\\" in filename or ".." in filename:
        raise HTTPException(status_code=400, detail="Invalid filename")

    filepath = os.path.join(KB_DIR, filename)
    if not os.path.exists(filepath):
        raise HTTPException(status_code=404, detail="Document not found")

    with open(filepath, "r", encoding="utf-8") as f:
        content = f.read()

    title = filename.replace("_", " ").replace(".txt", "").replace(".md", "")
    # Escape HTML special chars
    escaped = content.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    # Convert blank lines to paragraph breaks
    paragraphs = "".join(
        f"<p>{line}</p>" if line.strip() else "<br>"
        for line in escaped.splitlines()
    )

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>{title}</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
            max-width: 800px; margin: 40px auto; padding: 0 24px;
            color: #1a1a2e; line-height: 1.7; background: #f9fafb; }}
    h1   {{ font-size: 1.6rem; color: #2e7d32; border-bottom: 2px solid #a5d6a7;
            padding-bottom: 12px; margin-bottom: 24px; }}
    p    {{ margin: 0 0 8px; }}
    .badge {{ display: inline-block; background: #e8f5e9; color: #2e7d32;
              border: 1px solid #a5d6a7; border-radius: 6px; padding: 2px 10px;
              font-size: 0.8rem; margin-bottom: 24px; }}
  </style>
</head>
<body>
  <span class="badge">📚 Knowledge Base</span>
  <h1>📄 {title}</h1>
  {paragraphs}
</body>
</html>"""
    return HTMLResponse(content=html)


@router.get("/profile")
async def get_profile():
    """Return the contents of User_Profile.txt."""
    filepath = os.path.join(KB_DIR, "User_Profile.txt")
    if not os.path.exists(filepath):
        return {"content": ""}
    with open(filepath, "r", encoding="utf-8") as f:
        return {"content": f.read()}


class ProfileRequest(BaseModel):
    name: str = ""
    role: str = ""
    department: str = ""
    location: str = ""
    email: str = ""
    about: str = ""
    skills: str = ""
    current_project: str = ""
    education: str = ""
    fun_facts: str = ""


@router.post("/profile")
async def save_profile(data: ProfileRequest):
    """Write submitted profile data to User_Profile.txt and reindex ChromaDB."""
    lines = ["PINNACLE AI — EMPLOYEE PROFILE", "=" * 32, ""]

    def add(label, value):
        if value.strip():
            lines.append(f"{label}: {value.strip()}")

    add("Name", data.name)
    add("Role", data.role)
    add("Department", data.department)
    add("Location", data.location)
    add("Email", data.email)

    if data.about.strip():
        lines.append("")
        lines.append("About:")
        lines.append(data.about.strip())

    if data.skills.strip():
        lines.append("")
        lines.append("Skills and Interests:")
        for s in data.skills.splitlines():
            s = s.strip().lstrip("-").strip()
            if s:
                lines.append(f"- {s}")

    if data.current_project.strip():
        lines.append("")
        lines.append("Current Project:")
        lines.append(data.current_project.strip())

    if data.education.strip():
        lines.append("")
        lines.append("Education:")
        lines.append(data.education.strip())

    if data.fun_facts.strip():
        lines.append("")
        lines.append("Fun Facts:")
        for f in data.fun_facts.splitlines():
            f = f.strip().lstrip("-").strip()
            if f:
                lines.append(f"- {f}")

    filepath = os.path.join(KB_DIR, "User_Profile.txt")
    with open(filepath, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    logger.info("User_Profile.txt updated — reindexing KB...")

    try:
        reindex()
        logger.info("KB reindex complete")
        return {"status": "ok", "message": "Profile saved and knowledge base updated!"}
    except Exception as e:
        logger.warning(f"Reindex failed (restart backend to apply): {e}")
        return {"status": "ok", "message": "Profile saved! Restart the backend once to apply changes to the knowledge base."}


@router.get("/reindex")
async def force_reindex():
    """Force delete and rebuild the ChromaDB KB index."""
    try:
        reindex()
        from app.agent.kb import _get_docs_store
        store = _get_docs_store()
        count = store._collection.count()
        return {"status": "ok", "message": f"Reindex complete — {count} chunks in KB"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/kb-status")
async def kb_status():
    """Check how many chunks are in the KB index."""
    try:
        from app.agent.kb import _get_docs_store
        store = _get_docs_store()
        count = store._collection.count()
        return {"status": "ok", "chunks": count}
    except Exception as e:
        return {"status": "error", "detail": str(e)}


@router.get("/health")
async def health_check():
    """Simple ping endpoint — visit /api/health to confirm the server is up."""
    return {"status": "ok"}
