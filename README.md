# InsightBot — AI-Powered Internal Assistant

InsightBot is an intelligent chatbot built for Pinnacle AI that answers employee queries by searching internal company documents, live web search, or responding directly — automatically routing each question to the right source.

---

## What it does

- **Knowledge Base Search** — searches internal HR, leave, payroll, and policy documents using RAG (Retrieval Augmented Generation)
- **Web Search** — falls back to live Tavily web search for general knowledge questions
- **Direct Chat** — handles casual conversation directly via LLM
- **Ambiguous queries** — asks the user to choose between KB and Web when it's unsure
- **Conversation Memory** — remembers past Q&A across sessions using ChromaDB
- **User Profile** — stores personal details so the bot can answer questions about the user
- **LLM-as-Judge Evaluation** — scores every answer on Accuracy, Relevance, Completeness (KB/Web) or Tone, Helpfulness, Clarity (Chat)
- **Reranking** — uses a CrossEncoder model to reorder retrieved chunks by true relevance before answering

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| LLM | Groq (`llama-3.3-70b-versatile`) |
| Embeddings | HuggingFace `all-MiniLM-L6-v2` |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| Vector Database | ChromaDB |
| Web Search | Tavily |
| Backend API | FastAPI (port 8000) |
| Frontend Server | Flask (port 5000) |
| Frontend | HTML + CSS + JavaScript |

---

## Project Structure

```
Web_agent/
│
├── backend/
│   ├── app/
│   │   ├── agent/
│   │   │   ├── builder.py      # Core agent logic — classification, routing, answering
│   │   │   ├── kb.py           # ChromaDB indexing, document search, conversation memory
│   │   │   ├── evaluator.py    # LLM-as-Judge evaluation (KB, Web, Chat)
│   │   │   └── tools.py        # Tavily web search tool
│   │   ├── api/
│   │   │   └── routes.py       # FastAPI endpoints
│   │   ├── core/
│   │   │   ├── config.py       # API keys and settings
│   │   │   └── logger.py       # Logging setup
│   │   └── main.py             # FastAPI app entry point
│   └── requirements.txt
│
├── frontend/
│   ├── index.html              # Main chat page
│   ├── login.html              # Login page
│   ├── profile.html            # User profile page
│   ├── css/
│   │   └── style.css
│   └── js/
│       └── app.js
│
├── knowledge_base/             # Internal .txt documents (HR, Leave, Payroll, etc.)
├── chroma_db/                  # ChromaDB vector index (auto-generated, do not commit)
├── frontend_server.py          # Flask server for frontend
├── .env.example                # API keys configuration
└── README.md
```

---

## Query Routing Flow

```
User types a question
         ↓
Step 1 — Query Rewriter
  Resolves pronouns ("them" → "casual leaves") using conversation history
         ↓
Step 2 — Keyword Pre-filter (no LLM)
  "latest", "news", "2026" → Web Search (instant)
  "leave policy", "payroll" → Knowledge Base (instant)
         ↓
Step 3 — LLM Classifier
  YES   → Knowledge Base
  NO    → Chat or Web Search
  MAYBE → Ask user to choose (KB or Web buttons shown)
         ↓
Step 4 — Route to source
  KB   → ChromaDB vector search → CrossEncoder Reranker → LLM answers from documents
  WEB  → Tavily web search → LLM summarizes results
  CHAT → LLM responds directly
         ↓
Step 5 — LLM-as-Judge evaluates the answer
         ↓
Step 6 — Response sent to frontend
  (answer + citations + evaluation scores + agent logs)
```

---

## Setup and Installation

### 1. Clone the repository

```bash
git clone <your-repo-url>
cd Web_agent
```

### 2. Install backend dependencies

```bash
cd backend
pip install -r requirements.txt
```

### 3. Configure API keys

Open `.env.example` and fill in your keys:

```
GROQ_API_KEY=your_groq_api_key_here
TAVILY_API_KEY=your_tavily_api_key_here
GROQ_MODEL=llama-3.3-70b-versatile
```

Get your keys from:
- Groq: https://console.groq.com
- Tavily: https://app.tavily.com

---

## Running the App

Open **two terminals**:

### Terminal 1 — Backend (FastAPI)

```bash
cd backend
uvicorn app.main:app --reload --port 8000
```

### Terminal 2 — Frontend (Flask)

```bash
python frontend_server.py
```

Then open your browser at:
```
http://localhost:5000
```

Login credentials:
- `varshini` / `varshini123`
- `admin` / `admin123`

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/api/query` | Main chat endpoint |
| `GET` | `/api/documents/{filename}` | View KB document as HTML page |
| `GET` | `/api/profile` | Read user profile |
| `POST` | `/api/profile` | Save user profile + reindex KB |
| `GET` | `/api/reindex` | Force rebuild ChromaDB index |
| `GET` | `/api/kb-status` | Check number of chunks in index |
| `GET` | `/api/health` | Confirm backend is running |

---

## Knowledge Base Documents

All documents are plain `.txt` files in `knowledge_base/`:

- `Pinnacle_HR_Policies.txt`
- `Pinnacle_Leave_Policy.txt`
- `Pinnacle_Payroll_and_Benefits.txt`
- `Pinnacle_Performance_and_Career.txt`
- `Pinnacle_Travel_and_Expense_Policy.txt`
- `Pinnacle_Code_of_Conduct.txt`
- `Pinnacle_Learning_and_Development.txt`
- `Pinnacle_Onboarding_Guide.txt`
- `Pinnacle_Tools_and_Access.txt`
- `Pinnacle_Project_Guidelines.txt`
- `User_Profile.txt`

To add a new document — drop a `.txt` file into `knowledge_base/` and hit:
```
http://localhost:8000/api/reindex
```

---

## Reindexing ChromaDB

Whenever you update or add documents, reindex so the bot picks up the changes:

**Option 1** — Open in browser:
```
http://localhost:8000/api/reindex
```

**Option 2** — Stop backend → delete `chroma_db/documents/` → restart backend

---

## Evaluation Metrics

| Source | Metrics |
|--------|---------|
| Knowledge Base | Accuracy, Relevance, Completeness (1–5) |
| Web Search | Accuracy, Relevance, Completeness (1–5) |
| Chat | Tone, Helpfulness, Clarity (1–5) |

Scores are shown as bar charts below every answer. Method used: **LLM-as-Judge**.

---

## Built By

**Varshini Prudhvi** — Developer at Deloitte
