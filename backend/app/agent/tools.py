# ============================================================
# tools.py — Web search tool definition
#
# This file sets up the Tavily search tool used by the agent.
#
# What is Tavily?
#   Tavily is a search engine built specifically for LLMs.
#   Unlike Google (which returns full web pages with ads and
#   irrelevant content), Tavily returns clean text snippets
#   that the LLM can directly read and summarize.
# ============================================================

from langchain_community.tools.tavily_search import TavilySearchResults
from app.core.config import settings
from app.core.logger import get_logger

logger = get_logger(__name__)


def get_search_tool() -> TavilySearchResults:
    """
    Creates and returns the Tavily web search tool.

    max_results controls how many web snippets are returned per search.
    3 is a good balance — enough context for the LLM without being overwhelming.
    """
    logger.debug(f"Loading search tool — max_results={settings.MAX_SEARCH_RESULTS}")

    return TavilySearchResults(
        max_results=settings.MAX_SEARCH_RESULTS,
        name="web_search",
        description=(
            # This description tells the LLM when it should use this tool
            "Search the web for up-to-date information on any topic. "
            "Use this when you need current facts, recent news, or "
            "information you are not confident about."
        ),
    )
