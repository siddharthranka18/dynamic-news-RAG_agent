import os
import re
from datetime import datetime
from dotenv import load_dotenv

# Core AI & Logic
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.messages import SystemMessage, HumanMessage

# Search & Scraping
from langchain_community.tools import DuckDuckGoSearchResults
from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# 1. Load Environment Variables
load_dotenv()

def run_dynamic_rag(query):
    # Setup local clock for temporal awareness
    today = datetime.today().strftime('%B %d, %Y')
    
    print(f"🚀 Starting Dynamic RAG for: '{query}'")
    
    # --- STEP 1: Search Latest Articles ---
    print("🔍 Searching the web for the freshest URLs...")
    search = DuckDuckGoSearchResults(num_results=3)
    raw_search_results = search.invoke(f"{query} after:2026-01-01")
    
    # Extract URLs from search string using regex
    urls = re.findall(r'https?://[^\s\]]+', raw_search_results)
    if not urls:
        return "I couldn't find any recent articles on that topic."
    
    # Load full content from the first 2-3 links
    print(f"📄 Scraping content from: {urls[:2]}")
    print(f"[Tool Execution] 📄 Downloading full articles from: {urls[:2]}")
    try:
        # We add a "User-Agent" header to bypass anti-bot protection on news sites
        loader = WebBaseLoader(
            urls[:2],
            requests_kwargs={
                "headers": {
                    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36"
                }
            }
        )
        full_articles = loader.load()
    except Exception as e:
        return f"Error loading websites: {e}"
    docs = loader.load()

    # --- STEP 2: Chunk Articles ---
    print("✂️  Chunking website data into small pieces...")
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    all_splits = text_splitter.split_documents(docs)

    # --- STEP 3: Store Embeddings (Ephemeral/Temporary) ---
    print("🧠 Creating vector embeddings (Local HuggingFace model)...")
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    
    # We create the database in-memory so it's fresh every time
    vectorstore = Chroma.from_documents(
        documents=all_splits, 
        embedding=embeddings
    )

    # --- STEP 4: Retrieve Semantically ---
    print("🎯 Filtering the best chunks for the LLM...")
    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})
    relevant_docs = retriever.invoke(query)
    context_text = "\n\n".join([doc.page_content for doc in relevant_docs])

    # --- STEP 5: Send Best Chunks to LLM (Groq) ---
    print("🤖 Finalizing answer with LLaMA 3.1...")
    llm = ChatGroq(model="llama-3.1-8b-instant", temperature=0)
    
    messages = [
        SystemMessage(content=f"""
        You are a highly accurate news analyst. 
        Today's Date: {today}.
        
        Answer the user's question using ONLY the provided web context. 
        If the context is insufficient, explain what you found but note the missing info.
        
        CONTEXT FROM WEB:
        {context_text}
        """),
        HumanMessage(content=query)
    ]
    
    response = llm.invoke(messages)
    return response.content

# Execution
if __name__ == "__main__":
    # Test Question (e.g., IPL 2026 scenario)
    question = "what is current situation of indian IT industry are there job hirings in 2026 or only layoffs?"
    answer = run_dynamic_rag(question)
    
    print("\n" + "="*50)
    print("✅ FINAL DYNAMIC RAG RESPONSE:")
    print(answer)