# 📰 Dynamic News RAG Agent

A real-time **Retrieval-Augmented Generation (RAG)** pipeline that searches the live web for news, scrapes full article content, embeds it into a temporary vector store, and uses **Groq's LLaMA 3.1** to answer user questions with up-to-date context — all in a single pipeline run.

---

## 🧠 How It Works

```
User Query
   │
   ▼
🔍 DuckDuckGo Search  ──► Fetches top 3 latest article URLs
   │
   ▼
📄 WebBaseLoader      ──► Scrapes full article content (with browser User-Agent)
   │
   ▼
✂️  Text Splitter      ──► Chunks articles (1000 chars, 150 overlap)
   │
   ▼
🧠 HuggingFace Embed  ──► Converts chunks → vectors (all-MiniLM-L6-v2, runs locally)
   │
   ▼
🗄️  ChromaDB (in-memory) ──► Stores & retrieves top-4 semantically relevant chunks
   │
   ▼
🤖 Groq LLaMA 3.1    ──► Generates a grounded, date-aware answer
   │
   ▼
✅  Final Answer
```

---

## 📁 Project Structure

```
ai/
├── agent_news.py      # 🚀 Main dynamic RAG pipeline (live web search + answer)
├── requirements.txt   # Core dependencies
├── pyproject.toml     # Project metadata & full dependency list
├── .env               # API keys (not committed)
├── .gitignore         # Excludes .env, venv, vector DBs, pycache
└── vector_db/         # (gitignored) Persistent Chroma DB (ephemeral, not used at runtime)
```

---

## 🗂️ File Breakdown

### `agent_news.py` — The Core Agent
This is the main file. It implements a fully **dynamic, live-web RAG** pipeline via the `run_dynamic_rag(query)` function:

| Step | Action | Detail |
|------|--------|--------|
| 1 | **Web Search** | Uses `DuckDuckGoSearchResults` to get 3 fresh article URLs, filtered post `2026-01-01` |
| 2 | **Web Scraping** | `WebBaseLoader` downloads full HTML content with a Chrome-like User-Agent to avoid bot blocks |
| 3 | **Chunking** | `RecursiveCharacterTextSplitter` splits content into 1000-char chunks with 150-char overlap |
| 4 | **Embedding** | `HuggingFaceEmbeddings` (`all-MiniLM-L6-v2`) runs **locally** — no API cost for embeddings |
| 5 | **Vector Store** | `Chroma` created **in-memory** (ephemeral — fresh each run, no stale data) |
| 6 | **Retrieval** | Top 4 most semantically relevant chunks retrieved for the query |
| 7 | **Generation** | `ChatGroq` with `llama-3.1-8b-instant` answers using only the retrieved context |

The LLM is given today's date for temporal awareness and is instructed to stay strictly within the retrieved context.

---

## ⚙️ Setup & Installation

### Prerequisites
- Python 3.10+
- A [Groq API key](https://console.groq.com/) (free tier available)

### 1. Clone the Repository
```bash
git clone https://github.com/siddharthranka18/dynamic-news-RAG_agent.git
cd dynamic-news-RAG_agent
```

### 2. Create & Activate a Virtual Environment
```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install langchain langchain-groq langchain-huggingface langchain-chroma \
            langchain-community chromadb python-dotenv
```

### 4. Configure Environment Variables
Create a `.env` file in the project root:
```env
GROQ_API_KEY=your_groq_api_key_here
```

---

## 🚀 Usage

### Run the Dynamic News Agent
```bash
python agent_news.py
```

To ask your own question, edit the `question` variable at the bottom of `agent_news.py`:
```python
question = "What are the latest developments in AI regulation in 2026?"
answer = run_dynamic_rag(question)
```

**Example Output:**
```
🚀 Starting Dynamic RAG for: 'what is current situation of indian IT industry...'
🔍 Searching the web for the freshest URLs...
📄 Scraping content from: ['https://...', 'https://...']
✂️  Chunking website data into small pieces...
🧠 Creating vector embeddings (Local HuggingFace model)...
🎯 Filtering the best chunks for the LLM...
🤖 Finalizing answer with LLaMA 3.1...

==================================================
✅ FINAL DYNAMIC RAG RESPONSE:
Based on the latest reports, the Indian IT industry in 2026...
```

---

## 🛠️ Tech Stack

| Component | Technology |
|-----------|-----------|
| LLM | [Groq](https://groq.com/) — `llama-3.1-8b-instant` |
| Embeddings | [HuggingFace](https://huggingface.co/) — `all-MiniLM-L6-v2` (local) |
| Vector Store | [ChromaDB](https://www.trychroma.com/) (in-memory, ephemeral per run) |
| Web Search | [DuckDuckGo](https://duckduckgo.com/) via `langchain-community` |
| Web Scraping | `WebBaseLoader` (LangChain) |
| Orchestration | [LangChain](https://www.langchain.com/) |
| Config | `python-dotenv` |

---

## 🔑 Key Design Decisions

- **In-memory vector store**: ChromaDB is created fresh on every run in `agent_news.py`. This prevents stale data from influencing answers and ensures results are always based on the latest web content.
- **Local embeddings**: `all-MiniLM-L6-v2` runs entirely on your CPU — no API calls, no cost, no data sent externally for the embedding step.
- **User-Agent spoofing**: News sites often block scrapers. A realistic Chrome User-Agent header is used to bypass basic bot protection.
- **Date-aware prompting**: Today's date is injected into the system prompt, making the LLM temporally aware without needing a tool call.

---

## 📋 Dependencies

```
langchain
langchain-groq
langchain-huggingface
langchain-chroma
langchain-community
chromadb
python-dotenv
sentence-transformers   # pulled in by langchain-huggingface
```

---

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch: `git checkout -b feature/my-feature`
3. Commit your changes: `git commit -m 'Add my feature'`
4. Push and open a Pull Request

---

## 📄 License

This project is open-source. Feel free to use, modify, and distribute.
