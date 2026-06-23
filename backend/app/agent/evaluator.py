# ============================================================
# evaluator.py — Answer quality evaluator
#
# Evaluates every answer the LLM gives — both search-based answers
# and casual conversation replies.
#
# Two evaluation modes:
#   1. SEARCH — checks accuracy, relevance, completeness against sources
#   2. CHAT   — checks tone, helpfulness, clarity of the reply
#
# Results are logged automatically after every query.
# Nothing is shown to the user — this is for backend monitoring only.
# ============================================================

import json
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage
from app.core.config import settings
from app.core.logger import get_logger

logger = get_logger(__name__)

# Evaluator prompt for search-based answers
# Checks if the answer correctly reflects what Tavily returned
SEARCH_EVALUATOR_PROMPT = """
You are an answer quality evaluator.
Given a question, the web search results used, and the final answer,
rate the answer on these criteria with a score from 1 to 5:

1. Accuracy     - does the answer correctly reflect the search results?
2. Relevance    - does it directly address the user's question?
3. Completeness - does it cover the key points from the search results?
4. Faithfulness - is every claim in the answer grounded in the search results? No made-up information?

IMPORTANT: You MUST return all 4 scores. Respond in this exact JSON format only, no extra text:
{
  "accuracy": <score>,
  "relevance": <score>,
  "completeness": <score>,
  "faithfulness": <score>,
  "feedback": "<one sentence explanation>"
}
"""

# Evaluator prompt for KB-based answers
# Checks if the answer is faithful to the internal documents
KB_EVALUATOR_PROMPT = """
You are a knowledge base answer quality evaluator.
Given a question, the internal document excerpts retrieved, and the final answer,
rate the answer on these criteria with a score from 1 to 5:

1. Accuracy     - does the answer correctly reflect what the documents say? No hallucination?
2. Relevance    - does it directly address the user's question using the document content?
3. Completeness - does it cover all key points from the documents needed to answer fully?
4. Faithfulness - is every claim in the answer grounded in the source documents? No made-up information?

IMPORTANT: You MUST return all 4 scores. Respond in this exact JSON format only, no extra text:
{
  "accuracy": <score>,
  "relevance": <score>,
  "completeness": <score>,
  "faithfulness": <score>,
  "feedback": "<one sentence explanation>"
}
"""

# Evaluator prompt for casual conversation
# Checks if the reply was friendly, helpful and clear
CHAT_EVALUATOR_PROMPT = """
You are a conversation quality evaluator.
Given a user message and the assistant's reply,
rate the reply on these criteria with a score from 1 to 5:

1. Tone         - is the reply friendly and natural?
2. Helpfulness  - does it properly address what the user said?
3. Clarity      - is it easy to understand and concise?

Respond in this exact JSON format only, no extra text:
{
  "tone": <score>,
  "helpfulness": <score>,
  "clarity": <score>,
  "feedback": "<one sentence explanation>"
}
"""


def evaluate_search_answer(query: str, search_results: str, answer: str) -> dict:
    """
    Evaluates a search-based answer against the Tavily search results.

    Args:
        query:          The user's question.
        search_results: Raw text snippets from Tavily.
        answer:         The LLM's summarized answer.

    Returns:
        Dict with accuracy, relevance, completeness scores and feedback.
    """
    logger.info("Evaluating search answer...")

    llm = _get_llm()

    messages = [
        SystemMessage(content=SEARCH_EVALUATOR_PROMPT),
        HumanMessage(content=(
            f"Question: {query}\n\n"
            f"Search Results:\n{search_results}\n\n"
            f"Answer Given:\n{answer}"
        )),
    ]

    return _run_evaluation(llm, messages, mode="SEARCH")


def evaluate_kb_answer(query: str, document_chunks: str, answer: str) -> dict:
    """
    Evaluates a KB-based answer against the retrieved internal document chunks.

    Args:
        query:           The user's question.
        document_chunks: Text excerpts retrieved from ChromaDB.
        answer:          The LLM's answer generated from those chunks.

    Returns:
        Dict with accuracy, relevance, completeness scores and feedback.
    """
    logger.info("Evaluating KB answer...")

    llm = _get_llm()

    messages = [
        SystemMessage(content=KB_EVALUATOR_PROMPT),
        HumanMessage(content=(
            f"Question: {query}\n\n"
            f"Document Excerpts:\n{document_chunks}\n\n"
            f"Answer Given:\n{answer}"
        )),
    ]

    return _run_evaluation(llm, messages, mode="SEARCH")


def evaluate_chat_answer(query: str, answer: str) -> dict:
    """
    Evaluates a casual conversation reply for tone, helpfulness and clarity.

    Args:
        query:  The user's message.
        answer: The LLM's reply.

    Returns:
        Dict with tone, helpfulness, clarity scores and feedback.
    """
    logger.info("Evaluating chat response...")

    llm = _get_llm()

    messages = [
        SystemMessage(content=CHAT_EVALUATOR_PROMPT),
        HumanMessage(content=(
            f"User Message: {query}\n\n"
            f"Assistant Reply:\n{answer}"
        )),
    ]

    return _run_evaluation(llm, messages, mode="CHAT")


def _get_llm():
    """Returns the configured LLM instance for evaluation."""
    if settings.LLM_PROVIDER == "anthropic":
        from langchain_anthropic import ChatAnthropic
        return ChatAnthropic(
            model=settings.ANTHROPIC_MODEL,
            api_key=settings.ANTHROPIC_API_KEY,
            temperature=0,
        )
    if settings.LLM_PROVIDER == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(
            model=settings.GEMINI_MODEL,
            google_api_key=settings.GEMINI_API_KEY,
            temperature=0,
        )
    return ChatGroq(
        model=settings.GROQ_MODEL,
        api_key=settings.GROQ_API_KEY,
        temperature=0,
    )


def _run_evaluation(llm, messages: list, mode: str) -> dict:
    """
    Runs the evaluation LLM call, parses the JSON response, and logs the scores.

    Args:
        llm:      The LLM instance to use.
        messages: The prompt messages to send.
        mode:     'SEARCH' or 'CHAT' — determines which scores to log.
    """
    try:
        response = llm.invoke(messages)
        # Strip markdown code blocks if Claude wraps the JSON in ```json ... ```
        content = response.content.strip()
        if content.startswith("```"):
            content = content.split("```")[1]
            if content.startswith("json"):
                content = content[4:]
        scores = json.loads(content.strip())

        # If Claude didn't return faithfulness, default to accuracy score
        if mode == "SEARCH" and "faithfulness" not in scores:
            scores["faithfulness"] = scores.get("accuracy", 5)

        if mode == "SEARCH":
            logger.info(
                f"Search Evaluation — "
                f"Accuracy: {scores.get('accuracy')}/5 | "
                f"Relevance: {scores.get('relevance')}/5 | "
                f"Completeness: {scores.get('completeness')}/5 | "
                f"Faithfulness: {scores.get('faithfulness')}/5 | "
                f"Feedback: {scores.get('feedback')}"
            )
        else:
            logger.info(
                f"Chat Evaluation — "
                f"Tone: {scores.get('tone')}/5 | "
                f"Helpfulness: {scores.get('helpfulness')}/5 | "
                f"Clarity: {scores.get('clarity')}/5 | "
                f"Feedback: {scores.get('feedback')}"
            )

        return scores

    except json.JSONDecodeError:
        logger.warning(f"{mode} evaluator returned non-JSON response — skipping")
        return {}
    except Exception as e:
        logger.error(f"{mode} evaluation failed: {e}")
        return {}
