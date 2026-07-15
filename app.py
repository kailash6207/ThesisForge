import streamlit as st
import os
import gc
import json
import uuid
from datetime import datetime
from dotenv import load_dotenv
from tenacity import retry, stop_after_attempt, wait_exponential

# Document Loading & Processing
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# Paper fetching (arXiv + PubMed)
from fetcher import fetch_arxiv_papers, fetch_pubmed_papers

# --- LOAD ENVIRONMENT VARIABLES ---
load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

GROQ_MODEL = "llama-3.3-70b-versatile"
RETRIEVER_K = 6

# Avatars for chat — Streamlit's default icons rely on a Material Symbols
# ligature font that our custom styling breaks, so use plain emoji instead.
AVATARS = {"user": "🖋️", "assistant": "📖"}

@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=4, max=10),
    reraise=True,
)
def get_llm_response(chain, prompt):
    return chain.invoke(prompt)

# --- CONFIGURATION ---
current_dir = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(current_dir, "data")
ACTIVE_FILE = os.path.join(current_dir, "chat_history.json")       # current live session
ARCHIVE_FILE = os.path.join(current_dir, "chat_sessions_archive.json")  # past topic sessions
os.makedirs(DATA_DIR, exist_ok=True)

if "db_path" not in st.session_state:
    st.session_state.db_path = os.path.join(current_dir, f"chroma_db_{uuid.uuid4().hex[:6]}")
if "current_topic" not in st.session_state:
    st.session_state.current_topic = ""


# --- PERSISTENCE HELPERS ---
def load_json(path, default):
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return default
    return default


def save_json(path, data):
    try:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
    except Exception as e:
        st.warning(f"Could not save {os.path.basename(path)}: {e}")


def archive_session(topic, messages):
    """Save a topic's Q&A into the archive, updating it if it already exists."""
    if messages and topic:
        archive = load_json(ARCHIVE_FILE, [])

        # Look for an existing entry with the exact same topic name
        existing_idx = None
        for i, session in enumerate(archive):
            if session["topic"] == topic:
                existing_idx = i
                break

        new_entry = {
            "topic": topic,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "messages": messages,
        }

        # Overwrite the old session if it exists, otherwise append a new one
        if existing_idx is not None:
            archive[existing_idx] = new_entry
        else:
            archive.append(new_entry)

        save_json(ARCHIVE_FILE, archive)


def archive_current_session():
    """Save the current topic's Q&A into the archive before starting a new topic."""
    archive_session(st.session_state.current_topic, st.session_state.get("messages"))


def save_active_session():
    save_json(ACTIVE_FILE, {
        "topic": st.session_state.current_topic,
        "messages": st.session_state.messages,
    })


def reset_session():
    archive_current_session()
    st.session_state.messages = []
    st.session_state.current_topic = ""
    save_active_session()
    if "db" in st.session_state:
        del st.session_state.db
    st.session_state.db_path = os.path.join(current_dir, f"chroma_db_{uuid.uuid4().hex[:6]}")
    for f in os.listdir(DATA_DIR):
        try:
            os.remove(os.path.join(DATA_DIR, f))
        except Exception as e:
            st.warning(f"Cleanup warning: Could not delete {f}. It may be locked by another process.")
    gc.collect()


st.set_page_config(page_title="The Research Log", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Libre+Baskerville:ital,wght@0,400;0,700;1,400&family=Source+Sans+3:wght@400;500;600&family=JetBrains+Mono:wght@400;500&display=swap');

:root {
    --paper: #F6F3EC;
    --paper-deep: #EFEADD;
    --ink: #232323;
    --ink-soft: #5B5548;
    --accent-green: #2F4A3C;
    --accent-oxblood: #7A2E2E;
    --rule: #D9D2C2;
}

/* Base canvas */
.stApp, .stApp p, .stApp label,
.stApp span:not([data-testid="stIconMaterial"]):not([class*="material"]),
.stApp div:not([class*="material"]) {
    font-family: 'Source Sans 3', sans-serif;
}
.stApp {
    background-color: var(--paper);
    color: var(--ink);
}

/* Hide sidebar collapse control */
[data-testid="stSidebarCollapseButton"],
[data-testid="collapsedControl"] {
    display: none !important;
}

/* Protect any remaining Material icon ligatures app-wide */
[data-testid="stIconMaterial"],
span[class*="material-icons"],
span[class*="material-symbols"] {
    font-family: 'Material Symbols Outlined', 'Material Icons' !important;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background-color: var(--paper-deep);
    border-right: 1px solid var(--rule);
}
[data-testid="stSidebar"] *:not([data-testid="stIconMaterial"]):not([class*="material"]) {
    font-family: 'Source Sans 3', sans-serif;
}

/* Masthead */
.masthead {
    border-bottom: 2px solid var(--ink);
    padding-bottom: 0.6rem;
    margin-bottom: 0.3rem;
}
.masthead h1 {
    font-family: 'Libre Baskerville', serif;
    font-weight: 700;
    font-size: 2.4rem;
    letter-spacing: 0.01em;
    margin-bottom: 0;
    color: var(--ink);
}
.masthead .subtitle {
    font-family: 'Source Sans 3', sans-serif;
    font-size: 0.78rem;
    letter-spacing: 0.16em;
    text-transform: uppercase;
    color: var(--ink-soft);
    margin-top: -0.2rem;
}
.masthead .rule-thin {
    border-top: 1px solid var(--rule);
    margin-top: 0.5rem;
}

/* Section labels (small caps eyebrow style) */
.eyebrow {
    font-family: 'Source Sans 3', sans-serif;
    font-size: 0.7rem;
    font-weight: 600;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: var(--accent-green);
    margin-bottom: 0.15rem;
}

/* Sidebar headers */
[data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 {
    font-family: 'Libre Baskerville', serif;
    font-size: 1.05rem;
    color: var(--ink);
    border-top: 1px solid var(--rule);
    padding-top: 0.9rem;
    margin-top: 0.5rem;
}

/* Buttons: quiet outline, small caps */
.stButton > button {
    background-color: transparent;
    border: 1px solid var(--ink);
    color: var(--ink);
    font-family: 'Source Sans 3', sans-serif;
    font-size: 0.82rem;
    font-weight: 600;
    letter-spacing: 0.05em;
    text-transform: uppercase;
    border-radius: 2px;
    padding: 0.45rem 1rem;
    transition: all 0.15s ease;
}
.stButton > button:hover {
    background-color: var(--accent-green);
    border-color: var(--accent-green);
    color: var(--paper);
}

/* Text inputs / number inputs / selects: underline style, minimal chrome */
.stTextInput input, .stNumberInput input, .stSelectbox > div > div {
    background-color: var(--paper) !important;
    border: none !important;
    border-bottom: 1.5px solid var(--rule) !important;
    border-radius: 0 !important;
    color: var(--ink) !important;
    font-family: 'Source Sans 3', sans-serif !important;
}
.stTextInput input:focus, .stNumberInput input:focus {
    border-bottom: 1.5px solid var(--accent-green) !important;
    box-shadow: none !important;
}

/* Caption / key info in mono */
[data-testid="stCaptionContainer"], .stCaption {
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 0.72rem !important;
    color: var(--ink-soft) !important;
    letter-spacing: 0.01em;
}

/* Divider */
hr {
    border-top: 1px solid var(--rule) !important;
}

/* Chat messages */
[data-testid="stChatMessage"] {
    background-color: transparent;
    border-radius: 0;
    padding: 0.7rem 0;
    border-bottom: 1px solid var(--rule);
}

/* User question styled as epigraph */
[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {
    border-left: 3px solid var(--accent-oxblood);
    padding-left: 1rem;
}
[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) p {
    font-family: 'Libre Baskerville', serif;
    font-style: italic;
    font-size: 1.05rem;
    color: var(--ink);
}

/* Assistant answer */
[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-assistant"]) {
    border-left: 3px solid var(--accent-green);
    padding-left: 1rem;
}
[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-assistant"]) p {
    font-family: 'Source Sans 3', sans-serif;
    font-size: 0.96rem;
    line-height: 1.6;
    color: var(--ink);
}

/* Chat input */
[data-testid="stChatInput"] textarea {
    font-family: 'Source Sans 3', sans-serif !important;
    background-color: var(--paper) !important;
    border: 1px solid var(--rule) !important;
    border-radius: 2px !important;
}

/* Archive banner */
.archive-banner {
    font-family: 'Source Sans 3', sans-serif;
    font-size: 0.85rem;
    font-style: italic;
    color: var(--ink-soft);
    border-left: 3px solid var(--rule);
    padding: 0.5rem 1rem;
    margin-bottom: 1rem;
    background-color: var(--paper-deep);
}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="masthead">
    <h1>The Research Log</h1>
    <div class="subtitle">A Literature Review Companion</div>
    <div class="rule-thin"></div>
</div>
""", unsafe_allow_html=True)

if not GROQ_API_KEY:
    st.error("GROQ_API_KEY not found. Check your .env file.")
    st.stop()

if "messages" not in st.session_state:
    saved = load_json(ACTIVE_FILE, {"topic": "", "messages": []})
    if isinstance(saved, list):
        saved = {"topic": "", "messages": saved}
    saved_topic = saved.get("topic", "")
    saved_messages = saved.get("messages", [])

    if saved_messages and "db" not in st.session_state:
        archive_session(saved_topic, saved_messages)
        save_json(ACTIVE_FILE, {"topic": "", "messages": []})
        st.session_state.messages = []
        st.session_state.current_topic = ""
    else:
        st.session_state.messages = saved_messages
        st.session_state.current_topic = saved_topic

# --- SIDEBAR ---
with st.sidebar:
    st.caption(f"Key loaded: {GROQ_API_KEY[:8]}... | Model: {GROQ_MODEL}")

    if st.button("🗑️ Reset Everything"):
        reset_session()
        st.rerun()

    topic = st.text_input("Research Topic", "", placeholder="e.g. CRISPR gene editing")
    col1, col2 = st.columns(2)
    start_year = col1.number_input("Start Year", 2000, 2026, 2020)
    end_year = col2.number_input("End Year", 2000, 2026, 2026)
    limit = st.selectbox("Max Papers", options=[5, 10, 15, 20], index=0)
    filter_strictness = st.select_slider(
        "Relevance Filter",
        options=["Off", "Loose", "Balanced", "Strict"],
        value="Loose",
        help=(
            "Controls how aggressively off-topic papers get dropped before "
            "indexing. 'Off' keeps everything fetched. Stricter settings risk "
            "cutting genuinely relevant but loosely-worded papers."
        ),
    )

    # Data source toggles
    col_a, col_b = st.columns(2)
    with col_a:
        use_arxiv = st.checkbox("arXiv", value=True)
    with col_b:
        use_pubmed = st.checkbox("PubMed", value=False)

    # --- NEW BIBTEX LOGIC ---
    st.divider()
    st.markdown('<div class="eyebrow">Export Tools</div>', unsafe_allow_html=True)
    if st.button("📑 Generate BibTeX Citations"):
        if "db" not in st.session_state:
            st.warning("You need to fetch and process papers first!")
        else:
            with st.spinner("Writing citations..."):
                try:
                    # Retrieve all unique sources currently in the database
                    all_docs = st.session_state.db.get()
                    unique_sources = set(
                        os.path.basename(metadata.get("source", "Unknown"))
                        for metadata in all_docs["metadatas"]
                    )
                    
                    if unique_sources:
                        source_list = "\n".join(unique_sources)
                        cite_llm = ChatGroq(model=GROQ_MODEL, temperature=0, api_key=GROQ_API_KEY)
                        cite_prompt = (
                            f"You are an academic formatting assistant. Convert the following list of raw filenames "
                            f"into standard BibTeX citation formats. Infer the likely authors and years if they are missing, "
                            f"or use placeholders. Return ONLY the raw BibTeX code inside a markdown code block.\n\n"
                            f"Filenames:\n{source_list}"
                        )
                        citations = cite_llm.invoke(cite_prompt).content
                        
                        # Save the citations into the chat so they are archived automatically
                        st.session_state.messages.append({"role": "user", "content": "Generate BibTeX citations for the current papers."})
                        st.session_state.messages.append({"role": "assistant", "content": citations})
                        save_active_session()
                        st.rerun()
                except Exception as e:
                    st.error(f"Failed to generate citations: {e}")

    if st.button("Fetch & Process Papers"):
        if not topic.strip():
            st.warning("Please enter a research topic first.")
        else:
            if not use_arxiv and not use_pubmed:
                st.error("Please select at least one data source.")
                st.stop()

            # --- LLM Keyword Extraction ---
            with st.spinner("Distilling topic into optimized search keywords..."):
                try:
                    extract_llm = ChatGroq(model=GROQ_MODEL, temperature=0, api_key=GROQ_API_KEY)
                    prompt_text = (
                        f"You are an expert academic librarian. Convert the following research topic "
                        f"into 3 to 4 highly relevant search keywords. "
                        f"Do NOT use quotes, boolean operators (AND/OR), or punctuation. "
                        f"Just return the raw keywords separated by spaces.\n\nTopic: {topic}"
                    )
                    search_query = extract_llm.invoke(prompt_text).content.strip()
                    search_query = search_query.replace('`', '').replace('**', '')
                    st.success(f"Optimized search query: `{search_query}`")
                except Exception as e:
                    search_query = topic
                    st.warning(f"Keyword extraction failed ({type(e).__name__}: {e}). Using raw topic.")

            with st.spinner("Searching and processing..."):
                try:
                    # Archive the previous topic's conversation, then start clean
                    archive_current_session()
                    st.session_state.messages = []
                    st.session_state.current_topic = topic
                    save_active_session()
                    st.session_state.viewing_archived_session = None

                    for f in os.listdir(DATA_DIR):
                        try:
                            os.remove(os.path.join(DATA_DIR, f))
                        except Exception as e:
                            st.warning(f"Cleanup warning: Could not delete {f}. It may be locked.")

                    st.session_state.db_path = os.path.join(
                        current_dir, f"chroma_db_{uuid.uuid4().hex[:6]}"
                    )
                    if "db" in st.session_state:
                        del st.session_state.db

                    # Dynamically allocate limits based on selected sources
                    if use_arxiv and use_pubmed:
                        arxiv_limit = limit // 2
                        pubmed_limit = limit - arxiv_limit
                    elif use_arxiv:
                        arxiv_limit = limit
                        pubmed_limit = 0
                    else:
                        arxiv_limit = 0
                        pubmed_limit = limit

                    all_paths = []
                    if use_arxiv:
                        all_paths.extend(fetch_arxiv_papers(search_query, start_year, end_year, arxiv_limit))
                    if use_pubmed:
                        all_paths.extend(fetch_pubmed_papers(search_query, start_year, end_year, pubmed_limit))

                    if not all_paths:
                        st.warning(
                            "No papers with usable content were found for this topic/year "
                            "range. Try a broader topic or wider year range."
                        )
                    else:
                        docs = []
                        for path in all_paths:
                            try:
                                if path.lower().endswith(".pdf"):
                                    docs.extend(PyPDFLoader(path).load())
                                elif path.lower().endswith(".txt"):
                                    docs.extend(TextLoader(path, encoding="utf-8").load())
                            except Exception as e:
                                st.warning(f"Could not load {os.path.basename(path)}: {e}")

                        embedder = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

                        # Embed against the original user TOPIC, not the shortened search_query.
                        topic_vec = embedder.embed_query(topic)

                        def cosine_sim(a, b):
                            dot = sum(x * y for x, y in zip(a, b))
                            norm_a = sum(x * x for x in a) ** 0.5
                            norm_b = sum(y * y for y in b) ** 0.5
                            return dot / (norm_a * norm_b) if norm_a and norm_b else 0.0

                        doc_scores = {}
                        for doc in docs:
                            source = doc.metadata.get("source", "unknown")
                            doc_vec = embedder.embed_query(doc.page_content[:1000])
                            score = cosine_sim(topic_vec, doc_vec)
                            if source not in doc_scores or score > doc_scores[source]:
                                doc_scores[source] = score

                        scores = list(doc_scores.values())
                        MIN_FLOOR = 0.15

                        STRICTNESS_MULTIPLIERS = {
                            "Loose": 1.6,
                            "Balanced": 1.1,
                            "Strict": 0.7,
                        }

                        if filter_strictness == "Off":
                            keep_sources = set(doc_scores.keys())
                            dropped_sources = set()
                        else:
                            z = STRICTNESS_MULTIPLIERS[filter_strictness]
                            if len(scores) >= 3:
                                mean_score = sum(scores) / len(scores)
                                variance = sum((s - mean_score) ** 2 for s in scores) / len(scores)
                                std_score = variance ** 0.5
                                cutoff = max(MIN_FLOOR, mean_score - z * std_score)
                            else:
                                cutoff = MIN_FLOOR

                            keep_sources = {s for s, sc in doc_scores.items() if sc >= cutoff}
                            dropped_sources = {
                                os.path.basename(s) for s in doc_scores if s not in keep_sources
                            }

                            # Safety net: never end up with zero papers if at least
                            # some were fetched — fall back to the single best match.
                            if not keep_sources and doc_scores:
                                best_source = max(doc_scores, key=doc_scores.get)
                                keep_sources = {best_source}
                                dropped_sources.discard(os.path.basename(best_source))

                        relevant_docs = [
                            d for d in docs if d.metadata.get("source", "unknown") in keep_sources
                        ]

                        if dropped_sources:
                            st.caption(
                                f"Filtered out {len(dropped_sources)} low-relevance source(s): "
                                + ", ".join(sorted(dropped_sources))
                            )

                        if not relevant_docs:
                            st.warning(
                                "All fetched papers were filtered as low-relevance by the strictness setting. "
                                "This usually happens when the search API returns completely unrelated papers. "
                                "Try rewriting your topic."
                            )
                        else:
                            docs = relevant_docs
                            chunks = RecursiveCharacterTextSplitter(
                                chunk_size=1500, chunk_overlap=100
                            ).split_documents(docs)

                            st.session_state.db = Chroma.from_documents(
                                chunks,
                                embedder,
                                persist_directory=st.session_state.db_path,
                            )
                            st.success(
                                f"Indexed {len(set(d.metadata.get('source') for d in docs))} "
                                f"relevant paper(s) out of {len(all_paths)} fetched!"
                            )
                except Exception as e:
                    st.error(f"Error: {e}")

    # --- CHAT HISTORY BROWSER ---
    st.divider()
    st.markdown('<div class="eyebrow" style="margin-top:1.2rem;">Archive</div>', unsafe_allow_html=True)
    st.subheader("Past Topic Sessions")
    archive = load_json(ARCHIVE_FILE, [])
    if not archive:
        st.caption("No archived sessions yet. Fetching a new topic will archive the current chat.")
    else:
        for i, session in enumerate(reversed(archive)):
            real_index = len(archive) - 1 - i
            label = f"{session['topic']} — {session['timestamp']}"
            if st.button(label, key=f"session_{real_index}", use_container_width=True):
                st.session_state.viewing_archived_session = real_index
                st.rerun()

# --- MAIN CHAT AREA ---
if "viewing_archived_session" not in st.session_state:
    st.session_state.viewing_archived_session = None

if st.session_state.viewing_archived_session is not None:
    archive = load_json(ARCHIVE_FILE, [])
    idx = st.session_state.viewing_archived_session
    if idx < len(archive):
        session = archive[idx]
        st.markdown(
            f'<div class="archive-banner">From the archive — <strong>{session["topic"]}</strong> '
            f'&nbsp;·&nbsp; {session["timestamp"]} &nbsp;·&nbsp; read-only</div>',
            unsafe_allow_html=True,
        )
        
        # --- NEW EXPORT LOGIC ---
        col1, col2 = st.columns([1, 4])
        with col1:
            if st.button("⬅️ Back to chat"):
                st.session_state.viewing_archived_session = None
                st.rerun()
        with col2:
            # Generate markdown text for the export
            md_content = f"# Research Log: {session['topic']}\n*Date: {session['timestamp']}*\n\n---\n\n"
            for msg in session["messages"]:
                role = "User" if msg["role"] == "user" else "Assistant"
                md_content += f"### {role}\n{msg['content']}\n\n"
            
            st.download_button(
                label="📥 Download as Markdown",
                data=md_content,
                file_name=f"{session['topic'][:30].replace(' ', '_')}_export.md",
                mime="text/markdown"
            )
        for msg in session["messages"]:
            with st.chat_message(msg["role"], avatar=AVATARS.get(msg["role"])):
                st.markdown(msg["content"])
    else:
        st.session_state.viewing_archived_session = None
        st.rerun()

else:
    if st.session_state.current_topic:
        st.markdown(
            f'<div class="eyebrow">Current Entry — {st.session_state.current_topic}</div>',
            unsafe_allow_html=True,
        )

    if "db" in st.session_state:
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"], avatar=AVATARS.get(msg["role"])):
                st.markdown(msg["content"])

        if prompt := st.chat_input("Ask a question..."):
            st.session_state.messages.append({"role": "user", "content": prompt})
            save_active_session()
            with st.chat_message("user", avatar=AVATARS["user"]):
                st.markdown(prompt)

            with st.chat_message("assistant", avatar=AVATARS["assistant"]):
                try:
                    llm = ChatGroq(
                        model=GROQ_MODEL,
                        temperature=0,
                        api_key=GROQ_API_KEY,
                    )
                    retriever = st.session_state.db.as_retriever(
                        search_kwargs={"k": RETRIEVER_K}
                    )

                    def format_context(docs):
                        # Group chunks by source so multi-chunk papers stay
                        # together under one clear header, instead of each
                        # chunk appearing as an anonymous, unlabeled blob.
                        by_source = {}
                        for d in docs:
                            source = os.path.basename(d.metadata.get("source", "unknown"))
                            by_source.setdefault(source, []).append(d.page_content)

                        blocks = []
                        for source, pieces in by_source.items():
                            blocks.append(
                                f"=== SOURCE: {source} ===\n" + "\n".join(pieces)
                            )
                        return "\n\n".join(blocks)

                    prompt_template = ChatPromptTemplate.from_template(
                        "You are analyzing research papers. Each block below is labeled "
                        "with its source title (=== Source: Title ===).\n\n"
                        "CRITICAL FORMATTING INSTRUCTION: You must strictly format your entire response exactly like this:\n\n"
                        "**Sources:** [List the exact titles of the sources used to answer this question, separated by commas. If none, write 'None']\n\n"
                        "**Answer:** [Write your complete, detailed answer here. Do NOT include any citations, source titles, or tags anywhere inside this text.]\n\n"
                        "Do not blend details from different papers together. If something isn't stated in the "
                        "provided sources, say so explicitly rather than guessing.\n\n"
                        "{context}\n\nQuestion: {input}"
                    )
                    chain = (
                        {
                            "context": retriever | format_context,
                            "input": RunnablePassthrough(),
                        }
                        | prompt_template
                        | llm
                        | StrOutputParser()
                    )

                    response = get_llm_response(chain, prompt)
                    st.markdown(response)
                    st.session_state.messages.append(
                        {"role": "assistant", "content": response}
                    )
                    save_active_session()
                except Exception as e:
                    st.error(f"LLM call failed: {type(e).__name__}: {e}")
    else:
        st.markdown(
            '<div class="archive-banner">No entry open. Use the sidebar to fetch papers '
            'on a topic and begin a new entry.</div>',
            unsafe_allow_html=True,
        )