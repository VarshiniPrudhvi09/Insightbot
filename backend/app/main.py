# ============================================================
# main.py — Entry point of the FastAPI backend
#
# This file:
#   - Creates the FastAPI application instance
#   - Adds CORS middleware so the frontend (different port) can call the API
#   - Registers all API routes under the /api prefix
#   - Validates environment variables on server startup
# ============================================================

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.api.routes import router
from app.core.config import settings
from app.core.logger import get_logger
from app.agent.kb import _get_docs_store

logger = get_logger(__name__)

# Create the FastAPI app with metadata shown in /docs
app = FastAPI(
    title="LangChain Web Search Agent",
    description="An agent that searches the web and returns summarized answers.",
    version="1.0.0",
)

# CORS middleware — allows the frontend running on a different port
# (e.g. file:// or localhost:3000) to make requests to this backend
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.ALLOWED_ORIGINS,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register all routes from routes.py under the /api prefix
# e.g. /query becomes /api/query
app.include_router(router, prefix="/api")


@app.on_event("startup")
async def on_startup():
    """Runs once when the server starts — validates that all required API keys are present."""
    logger.info("Starting LangChain Web Search Agent API")
    try:
        settings.validate()
        logger.info("Environment variables validated successfully")
    except ValueError as e:
        logger.error(str(e))
        raise

    # Pre-load and index the knowledge base so first query is not slow
    logger.info("Loading Knowledge Base index...")
    _get_docs_store()
    logger.info("Knowledge Base ready")
