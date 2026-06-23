# ============================================================
# builder.py — Core agent logic
#
# Query routing order:
#   1. Search conversation memory  (personal info recall)
#   2. Search knowledge base docs  (Pinnacle AI policy documents)
#   3. Fall back to web search     (Tavily)
#   4. CHAT queries go direct to LLM (no KB or web search)
#
# Every response includes a "source" field:
#   "Conversation Memory" | "Knowledge Base" | "Web Search" | "Direct"
# ============================================================

import os
from langchain_groq import ChatGroq
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from app.agent.tools import get_search_tool
from app.agent.evaluator import evaluate_search_answer, evaluate_kb_answer, evaluate_chat_answer
from app.agent.kb import search_documents, search_conversations, save_conversation
from app.core.config import settings
from app.core.logger import get_logger

logger = get_logger(__name__)

# Categories derived from KB document filenames
KB_CATEGORIES = [
    "HR Policies",
    "Leave Policy",
    "Payroll and Benefits",
    "Performance and Career",
    "Travel and Expense Policy",
    "Code of Conduct",
    "Learning and Development",
    "Onboarding Guide",
    "Tools and Access",
    "Project Guidelines",
    "User Profile",
]

KB_FILTER_PROMPT = f"""
You are a strict topic classifier for InsightBot, an AI assistant for Pinnacle AI company.

The company Knowledge Base ONLY covers these specific internal company categories:
{chr(10).join(f'- {c}' for c in KB_CATEGORIES)}

Reply with ONLY one word — YES, NO, or MAYBE.

Rules:
- YES   → the question is CLEARLY and SPECIFICALLY about one of the above internal company categories
- NO    → anything about news, current events, technology trends, celebrities, science, sports, geography, or general world knowledge — even if it mentions AI, tech, or tools
- MAYBE → a short name or ambiguous phrase that could refer to a person/topic stored internally

CRITICAL: "latest news", "recent", "2026", "trending", technology news = always NO (web search needed).
CRITICAL: Specific internal topics (leave policy, HR policy, payroll, code of conduct, travel expense) = always YES.
CRITICAL: General technology or programming terms like "Python", "LangChain", "onboarding" that have no internal qualifier = always MAYBE.

Examples:
"what is the leave policy"             → YES
"how many sick leaves do I get"        → YES
"what is the salary hike"              → YES
"how do I raise a grievance"           → YES
"what tools do we use at pinnacle"     → YES
"how is performance evaluated"         → YES
"what is the dress code"               → YES
"tell me about myself"                 → YES
"what is my role"                      → YES
"what am I working on"                 → YES
"latest news in AI"                    → NO
"latest news in AI 2026"               → NO
"who is Elon Musk"                     → NO
"what is quantum computing"            → NO
"who won the cricket match"            → NO
"capital of France"                    → NO
"what is machine learning"             → NO
"recent developments in technology"   → NO
"top AI tools in 2026"                 → NO
"tell me about Python"                 → MAYBE
"tell me about onboarding"             → MAYBE
"what is LangChain"                    → MAYBE
"tell me about FastAPI"                → MAYBE
"tell me about insight bot"            → MAYBE
"tell me about insightbot"             → MAYBE
"who is varshini"                      → MAYBE
"who is varshini prudhvi"              → MAYBE
"who is the manager"                   → MAYBE
"""

CHAT_FILTER_PROMPT = """
You are a conversation classifier.
Decide if the user message is casual conversation that needs no search.
Reply with ONLY one word — CHAT or SEARCH.

- CHAT   → greetings, jokes, small talk, "how are you", "what can you do", "thank you"
- SEARCH → any question needing factual information from the web

Examples:
"hi"              → CHAT
"how are you"     → CHAT
"tell me a joke"  → CHAT
"thanks"          → CHAT
"who is Modi"     → SEARCH
"what is AI"      → SEARCH
"""

CHAT_PROMPT = """
You are a friendly and helpful assistant for Pinnacle AI called Search Agent.
You help users find information from company documents and the web.
For casual conversation, respond naturally and warmly.
If asked what you can do, explain that you can search the company knowledge base and the web.
Keep responses concise and friendly.
"""

KB_PROMPT = """
You are a helpful assistant for Pinnacle AI.
You will be given a user question and relevant excerpts from internal company documents.
Answer the question clearly and concisely using only the provided document content.
Do not make up any information — only use exactly what is in the provided excerpts.

Important:
- Always answer in general terms — never address the user by name or refer to any specific person.
- Use "you" to address the user, not their name.
- If the excerpts do not contain enough information to fully answer the question:
  Say: "I'm sorry, I couldn't find the specific information you're looking for in our knowledge base. Please reach out to your HR team directly for further assistance."
- Do NOT guess, assume, or fill in any details not explicitly present in the documents.
"""

SEARCH_PROMPT = """
You are a helpful assistant. You will be given a user question and web search results.
Summarize the search results into a clear, concise answer.
Only use the information from the search results.

Important rules:
- Never hallucinate or make up information not present in the search results.
- If the search results do not match what was asked or are about a different subject:
  Say: "I couldn't find relevant information about [exact topic asked]. However, I can help you find similar information — try asking about [suggest a related topic]."
- If the results are completely unrelated or empty:
  Say: "I couldn't find relevant information on this. I can help you find similar information — try rephrasing or asking about a related topic."
- Never present results about a different subject as if they answer what the user asked.
"""

MEMORY_PROMPT = """
You are a helpful assistant with access to past conversation history.
You will be given a user question and relevant excerpts from previous conversations.
Answer the question using the provided conversation history.
Be natural and conversational in your response.
"""

def _build_history(history: list[dict]) -> list:
    """Convert history dicts into LangChain message objects."""
    msgs = []
    for m in history[-6:]:  # keep last 6 turns (3 user + 3 assistant) to avoid token overload
        if m["role"] == "user":
            msgs.append(HumanMessage(content=m["content"]))
        elif m["role"] == "assistant":
            msgs.append(AIMessage(content=m["content"]))
    return msgs


def _rewrite_query(query: str, history: list[dict], llm) -> str:
    """
    If the query contains ambiguous pronouns (his/her/their/he/she/they/it/this/that),
    rewrite it using conversation history so the search makes sense standalone.
    Returns the rewritten query, or the original if no history or no ambiguity.
    """
    if not history:
        return query

    ambiguous = {"his", "her", "their", "he", "she", "they", "it", "this", "that", "them", "him"}
    # Strip punctuation before checking so "them?" matches "them"
    import re
    words = set(re.sub(r"[^\w\s]", "", query.lower()).split())
    if not words & ambiguous:
        return query

    # Build a short history summary for context
    recent = history[-4:]  # last 2 turns
    history_text = "\n".join(
        f"{'User' if m['role'] == 'user' else 'Assistant'}: {m['content']}"
        for m in recent
    )

    rewrite_prompt = f"""Given this conversation history:
{history_text}

Rewrite the following follow-up question into a complete, standalone search query by replacing any pronouns or references with the actual subject from the conversation history.
Follow-up question: {query}
Standalone search query (respond with ONLY the rewritten query, nothing else):"""

    try:
        response = llm.invoke([HumanMessage(content=rewrite_prompt)])
        rewritten = response.content.strip().strip('"').strip("'")
        if rewritten and rewritten != query:
            logger.info(f"Query rewritten: {query!r} → {rewritten!r}")
            return rewritten
    except Exception as e:
        logger.warning(f"Query rewrite failed: {e}")

    return query


def _log(logs: list, type: str, message: str):
    logs.append({"type": type, "message": message})
    logger.info(f"[{type.upper()}] {message}")


# Keywords that immediately signal casual chat — no LLM needed
_CHAT_KEYWORDS = {
    "hi", "hello", "hey", "how are you", "good morning", "good afternoon",
    "good evening", "good night", "thanks", "thank you", "bye", "goodbye",
    "tell me a joke", "what can you do", "who are you", "what are you",
}

# Keywords that immediately signal a web search is needed — no LLM needed
_WEB_KEYWORDS = {
    "latest", "news", "recent", "trending", "today", "breaking",
    "current events", "update", "2024", "2025", "2026", "2027",
    "who won", "score", "match", "weather", "stock", "price",
    "celebrity", "movie", "release", "launch", "announcement",
}

# Keywords that immediately signal a KB lookup
_KB_KEYWORDS = {
    "leave policy", "sick leave", "casual leave", "payroll", "salary",
    "appraisal", "increment", "grievance", "dress code", "code of conduct",
    "background verification", "bgv", "travel expense",
    "reimbursement", "learning and development", "tools access",
    "hr policy", "my role", "about myself", "tell me about me",
    "which project is", "what project", "what skills",
    "pinnacle ai", "about pinnacle", "tell me about pinnacle",
    "varshini", "varshini prudhvi",
}


def _classify_query(query: str, llm, logs: list, history: list = []) -> str:
    _log(logs, "classify", "Classifying query type...")

    q_lower = query.lower()

    # Fast keyword pre-filter — bypass LLM for obvious cases
    if any(kw == q_lower.strip("?!. ") or kw in q_lower for kw in _CHAT_KEYWORDS):
        _log(logs, "classify", "Keyword match → Chat (skipping LLM classifier)")
        return "CHAT"

    if any(kw in q_lower for kw in _WEB_KEYWORDS):
        _log(logs, "classify", "Keyword match → Web Search (skipping LLM classifier)")
        return "WEB"

    if any(kw in q_lower for kw in _KB_KEYWORDS):
        _log(logs, "classify", "Keyword match → Knowledge Base (skipping LLM classifier)")
        return "KB"

    # Build history context for follow-up awareness
    history_context = ""
    if history:
        recent = history[-4:]
        history_context = "Recent conversation:\n" + "\n".join(
            f"{'User' if m['role'] == 'user' else 'Assistant'}: {m['content'][:120]}"
            for m in recent
        ) + "\n\n"

    full_query = f"{history_context}Question: {query}"

    # Step 1 — check if query matches any KB category (LLM semantic comparison)
    kb_check = llm.invoke([
        SystemMessage(content=KB_FILTER_PROMPT),
        HumanMessage(content=full_query),
    ])
    kb_reply = kb_check.content.strip().upper()

    if "YES" in kb_reply:
        _log(logs, "classify", "Query matched KB categories — routing to Knowledge Base")
        return "KB"

    if "MAYBE" in kb_reply:
        _log(logs, "classify", "Query is ambiguous — asking user to choose source")
        return "UNCLEAR"

    # Step 2 — not KB, decide between CHAT and WEB
    chat_check = llm.invoke([
        SystemMessage(content=CHAT_FILTER_PROMPT),
        HumanMessage(content=full_query),
    ])
    result = "CHAT" if "CHAT" in chat_check.content.strip().upper() else "WEB"
    _log(logs, "classify", f"Query classified as: {result}")
    return result


def _handle_chat(query: str, llm: ChatGroq, logs: list, history: list) -> dict:
    _log(logs, "info", "Casual conversation — responding directly")
    messages = [
        SystemMessage(content=CHAT_PROMPT),
        *_build_history(history),
        HumanMessage(content=query),
    ]
    response = llm.invoke(messages)
    _log(logs, "llm", "Response generated by LLM")

    evaluation = evaluate_chat_answer(query, response.content)
    if evaluation:
        _log(logs, "evaluate",
             f"Tone: {evaluation.get('tone')}/5 | "
             f"Helpfulness: {evaluation.get('helpfulness')}/5 | "
             f"Clarity: {evaluation.get('clarity')}/5")

    _log(logs, "success", "Response ready")
    return {
        "answer": response.content,
        "citations": [],
        "evaluation": evaluation,
        "source": "Direct",
        "logs": logs,
    }


def _handle_kb(query: str, llm: ChatGroq, logs: list, kb_results: list, history: list) -> dict:
    """Answer from knowledge base documents."""
    _log(logs, "info", f"Answering from Knowledge Base ({len(kb_results)} relevant chunks)")

    context = "\n\n---\n\n".join(doc.page_content for doc, _ in kb_results)
    top_score = kb_results[0][1] if kb_results else 0
    _log(logs, "info", f"Best match confidence: {top_score:.0%}")

    # Extract unique document filenames as citations
    seen = set()
    citations = []
    for doc, score in kb_results:
        source_path = doc.metadata.get("source", "")
        filename = os.path.basename(source_path)
        if filename and filename not in seen:
            seen.add(filename)
            # Convert filename to readable title
            title = filename.replace("_", " ").replace(".txt", "")
            citations.append({"title": title, "url": f"http://localhost:8000/api/documents/{filename}"})
            _log(logs, "info", f"Document: {filename}")

    messages = [
        SystemMessage(content=KB_PROMPT),
        *_build_history(history),
        HumanMessage(content=f"Question: {query}\n\nDocument excerpts:\n{context}"),
    ]
    response = llm.invoke(messages)
    _log(logs, "llm", "LLM answered using Knowledge Base content")

    evaluation = evaluate_kb_answer(query, context, response.content)
    if evaluation:
        _log(logs, "evaluate",
             f"Accuracy: {evaluation.get('accuracy')}/5 | "
             f"Relevance: {evaluation.get('relevance')}/5 | "
             f"Completeness: {evaluation.get('completeness')}/5 | "
             f"Faithfulness: {evaluation.get('faithfulness')}/5")

    _log(logs, "success", "Response ready — source: Knowledge Base")
    return {
        "answer": response.content,
        "citations": citations,
        "evaluation": evaluation,
        "source": "Knowledge Base",
        "logs": logs,
    }


def _handle_memory(query: str, llm, logs: list, mem_results: list, history: list) -> dict:
    """Answer from past conversation memory."""
    _log(logs, "info", f"Answering from Conversation Memory ({len(mem_results)} memories found)")

    context = "\n\n---\n\n".join(doc.page_content for doc, _ in mem_results)

    messages = [
        SystemMessage(content=MEMORY_PROMPT),
        *_build_history(history),
        HumanMessage(content=f"Question: {query}\n\nPast conversations:\n{context}"),
    ]
    response = llm.invoke(messages)
    _log(logs, "llm", "LLM answered using conversation memory")

    evaluation = evaluate_search_answer(query, context, response.content)
    if evaluation:
        _log(logs, "evaluate",
             f"Accuracy: {evaluation.get('accuracy')}/5 | "
             f"Relevance: {evaluation.get('relevance')}/5 | "
             f"Completeness: {evaluation.get('completeness')}/5 | "
             f"Faithfulness: {evaluation.get('faithfulness')}/5")

    _log(logs, "success", "Response ready — source: Conversation Memory")

    return {
        "answer": response.content,
        "citations": [],
        "evaluation": evaluation or None,
        "source": "Conversation Memory",
        "logs": logs,
    }


def _handle_search(query: str, llm: ChatGroq, logs: list, history: list) -> dict:
    """Fall back to web search via Tavily."""
    _log(logs, "search", "Searching the web via Tavily...")

    search_tool = get_search_tool()
    results = search_tool.invoke(query)
    _log(logs, "search", f"Found {len(results)} search results")

    for i, r in enumerate(results, 1):
        _log(logs, "info", f"Source {i}: {r.get('url', 'unknown')}")

    citations = [
        {"title": r.get("title") or r.get("url", "Source"), "url": r.get("url", "")}
        for r in results if r.get("url")
    ]

    results_text = "\n\n".join(
        f"Source: {r.get('url', 'unknown')}\n{r.get('content', '')}"
        for r in results
    )

    _log(logs, "llm", "Sending results to LLM for summarization...")
    messages = [
        SystemMessage(content=SEARCH_PROMPT),
        *_build_history(history),
        HumanMessage(content=f"Question: {query}\n\nSearch results:\n{results_text}"),
    ]
    response = llm.invoke(messages)
    _log(logs, "llm", "LLM summarization complete")

    evaluation = evaluate_search_answer(query, results_text, response.content)
    if evaluation:
        _log(logs, "evaluate",
             f"Accuracy: {evaluation.get('accuracy')}/5 | "
             f"Relevance: {evaluation.get('relevance')}/5 | "
             f"Completeness: {evaluation.get('completeness')}/5 | "
             f"Faithfulness: {evaluation.get('faithfulness')}/5")

    _log(logs, "success", "Response ready — source: Web Search")
    return {
        "answer": response.content,
        "citations": citations,
        "evaluation": evaluation,
        "source": "Web Search",
        "logs": logs,
    }


def run_query(query: str, history: list[dict] | None = None, force_route: str | None = None) -> dict:
    """
    Main entry point. Routing order:
      CHAT  → direct LLM response
      SEARCH → 1. Conversation Memory
               2. Knowledge Base documents
               3. Web Search (fallback)
    Saves every Q&A to conversation memory for future recall.
    """
    logger.info(f"Running query: {query!r}")
    logs = []
    history = history or []

    if settings.LLM_PROVIDER == "anthropic":
        llm = ChatAnthropic(
            model=settings.ANTHROPIC_MODEL,
            api_key=settings.ANTHROPIC_API_KEY,
            temperature=0,
        )
    elif settings.LLM_PROVIDER == "gemini":
        llm = ChatGoogleGenerativeAI(
            model=settings.GEMINI_MODEL,
            google_api_key=settings.GEMINI_API_KEY,
            temperature=0,
        )
    else:
        llm = ChatGroq(
            model=settings.GROQ_MODEL,
            api_key=settings.GROQ_API_KEY,
            temperature=0,
        )

    # Step 1 — rewrite query FIRST to resolve pronouns before classification
    search_query = _rewrite_query(query, history, llm)
    if search_query != query:
        _log(logs, "info", f"Query expanded to: {search_query!r}")

    # Step 2 — classify (or use forced route from user choice)
    if force_route in ("KB", "WEB", "CHAT"):
        query_type = force_route
        _log(logs, "classify", f"User selected route: {force_route}")
    else:
        query_type = _classify_query(search_query, llm, logs, history)

    # If classifier is unsure, ask the user to choose
    if query_type == "UNCLEAR":
        _log(logs, "classify", "Returning clarification options to user")
        return {
            "answer": "I'm not sure where to look for this. Would you like me to search the **Knowledge Base** (internal documents) or the **Web**?",
            "citations": [],
            "evaluation": None,
            "source": "Clarify",
            "logs": logs,
        }

    if query_type == "CHAT":
        result = _handle_chat(query, llm, logs, history)

    elif query_type == "KB":
        _log(logs, "info", "Searching Knowledge Base...")
        kb_results = search_documents(search_query)
        if kb_results:
            result = _handle_kb(search_query, llm, logs, kb_results, history)
        else:
            _log(logs, "warning", "KB returned no match")
            result = {
                "answer": "I'm sorry, I couldn't find the specific information you're looking for in our knowledge base. Please reach out to your HR team directly for further assistance.",
                "citations": [],
                "evaluation": None,
                "source": "Knowledge Base",
                "logs": logs,
            }

    else:  # WEB
        # Skip conversation memory if user explicitly chose Web Search
        if force_route == "WEB":
            _log(logs, "info", "User selected Web Search — skipping memory check")
            result = _handle_search(search_query, llm, logs, history)
        else:
            # Check conversation memory — skip if the stored answer came from Planner (stale)
            _log(logs, "info", "Checking conversation memory...")
            mem_results = search_conversations(search_query)
            # Only use memory if the previous answer was a simple web/chat answer, not a planner result
            if mem_results and "planner" not in mem_results[0][0].page_content.lower():
                _log(logs, "info", f"Found {len(mem_results)} relevant memories")
                result = _handle_memory(query, llm, logs, mem_results, history)
            else:
                _log(logs, "info", "No memory match — searching the web...")
                result = _handle_search(search_query, llm, logs, history)

    # Only save to memory if it came from web search or direct chat
    # KB and Planner answers don't need to be saved — they always come from documents/fresh search
    if result.get("source") in ("Web Search", "Direct", "Conversation Memory"):
        save_conversation(query, result["answer"])

    return result
