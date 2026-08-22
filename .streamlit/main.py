import os
import uuid
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv

# LangChain Imports
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# Local Imports
from fetcher import fetch_arxiv_papers, fetch_pubmed_papers

load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = "llama-3.3-70b-versatile"

app = FastAPI(title="Research RAG API")

# Allow frontend to communicate if hosted on a different port during dev
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- GLOBAL STATE (Replaces st.session_state) ---
# In a production app, use a proper database/Redis for session management.
APP_STATE = {
    "db": None,
    "current_topic": "",
    "messages": []
}

DATA_DIR = "./data"
os.makedirs(DATA_DIR, exist_ok=True)

# --- REQUEST MODELS ---
class FetchRequest(BaseModel):
    topic: str
    start_year: int = 2020
    end_year: int = 2026
    limit: int = 10
    use_arxiv: bool = True
    use_pubmed: bool = False

class ChatRequest(BaseModel):
    message: str

# --- ENDPOINTS ---

@app.get("/")
async def serve_frontend():
    """Serves your custom Tailwind index.html"""
    if os.path.exists("index.html"):
        return FileResponse("index.html")
    return {"error": "index.html not found"}

@app.post("/api/fetch")
async def fetch_and_process(req: FetchRequest):
    """Downloads papers and builds the Chroma vector database."""
    if not req.use_arxiv and not req.use_pubmed:
        raise HTTPException(status_code=400, detail="Select at least one source.")

    # 1. Fetch paths
    arxiv_limit = req.limit if not req.use_pubmed else req.limit // 2
    pubmed_limit = req.limit if not req.use_arxiv else req.limit - arxiv_limit
    
    all_paths = []
    if req.use_arxiv:
        all_paths.extend(fetch_arxiv_papers(req.topic, req.start_year, req.end_year, arxiv_limit))
    if req.use_pubmed:
        all_paths.extend(fetch_pubmed_papers(req.topic, req.start_year, req.end_year, pubmed_limit))

    if not all_paths:
        raise HTTPException(status_code=404, detail="No papers found for this topic/year.")

    # 2. Load Documents
    docs = []
    for path in all_paths:
        try:
            if path.lower().endswith(".pdf"):
                docs.extend(PyPDFLoader(path).load())
            elif path.lower().endswith(".txt"):
                docs.extend(TextLoader(path, encoding="utf-8").load())
        except Exception as e:
            print(f"Skipping {path}: {e}")

    # 3. Index into Chroma
    embedder = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    chunks = RecursiveCharacterTextSplitter(
        chunk_size=1500, chunk_overlap=100
    ).split_documents(docs)

    db_path = os.path.join("./", f"chroma_db_{uuid.uuid4().hex[:6]}")
    APP_STATE["db"] = Chroma.from_documents(chunks, embedder, persist_directory=db_path)
    APP_STATE["current_topic"] = req.topic
    APP_STATE["messages"] = []

    return {
        "status": "success",
        "message": f"Indexed {len(set(d.metadata.get('source') for d in docs))} papers.",
        "db_path": db_path
    }

@app.post("/api/chat")
async def chat_with_papers(req: ChatRequest):
    """Handles Q&A against the loaded papers."""
    if not APP_STATE["db"]:
        raise HTTPException(status_code=400, detail="No papers indexed. Please fetch first.")

    llm = ChatGroq(model=GROQ_MODEL, temperature=0, api_key=GROQ_API_KEY)
    retriever = APP_STATE["db"].as_retriever(search_kwargs={"k": 6})

    def format_context(docs):
        by_source = {}
        for d in docs:
            source = os.path.basename(d.metadata.get("source", "unknown"))
            by_source.setdefault(source, []).append(d.page_content)
        return "\n\n".join([f"=== SOURCE: {s} ===\n" + "\n".join(p) for s, p in by_source.items()])

    prompt_template = ChatPromptTemplate.from_template(
        "You are analyzing research papers. Answer based ONLY on the context below.\n\n"
        "**Sources:** [List exact source titles]\n\n"
        "**Answer:** [Your detailed answer]\n\n"
        "{context}\n\nQuestion: {input}"
    )

    chain = (
        {"context": retriever | format_context, "input": RunnablePassthrough()}
        | prompt_template
        | llm
        | StrOutputParser()
    )

    try:
        response_text = chain.invoke(req.message)
        
        # Save to local state
        APP_STATE["messages"].append({"role": "user", "content": req.message})
        APP_STATE["messages"].append({"role": "assistant", "content": response_text})
        
        return {"response": response_text}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
