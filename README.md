# Research RAG: AI Literature Assistant 🔬

An intelligent Retrieval-Augmented Generation (RAG) system designed to automate academic literature reviews. This tool dynamically fetches, reads, and indexes research papers from **arXiv** and **PubMed**, allowing users to query the aggregate knowledge using Groq's high-speed LLaMA models.

## 📑 Table of Contents
1. [System Workflows](#-system-workflows)
   - [Document Ingestion Pipeline](#1-document-ingestion-pipeline)
   - [RAG Retrieval & Chat Workflow](#2-rag-retrieval--chat-workflow)
2. [UI/UX Redesign Strategy](#-uiux-redesign-strategy)
   - [Current Layout Limitations](#current-layout-limitations)
   - [Structural & Accessibility Improvements](#structural--accessibility-improvements)
   - [Wireframes (Before & After)](#interface-wireframes)
3. [Installation & Setup](#-installation--setup)
4. [Implementation Notes](#-implementation-notes)
5. [License](#-license)

---

## ⚙️ System Workflows

The application operates on two primary automated workflows: fetching/indexing literature, and retrieving/answering queries. 

### 1. Document Ingestion Pipeline
This workflow triggers when a user enters a research topic and clicks "Fetch & Process Papers."

```mermaid
graph TD
    Start([User Inputs Topic & Params]) --> LLM_Ext[LLM Keyword Extraction]
    LLM_Ext --> Fetch_Nodes{Select Sources}
    
    Fetch_Nodes -->|arXiv Selected| Fetch_Arxiv[Search arXiv API]
    Fetch_Nodes -->|PubMed Selected| Fetch_PubMed[Search PubMed E-Utils]
    
    Fetch_Arxiv --> Check_PDF{PDF Available?}
    Check_PDF -->|Yes| Parse_PDF[PyPDFLoader]
    Check_PDF -->|No| Parse_Abs[TextLoader: Abstract]
    
    Fetch_PubMed --> Parse_XML[Extract XML Abstracts]
    
    Parse_PDF --> Combine[Combine Document Pool]
    Parse_Abs --> Combine
    Parse_XML --> Combine
    
    Combine --> Embed_Topic[Embed Original Topic]
    Embed_Topic --> Score[Calculate Cosine Similarity]
    
    Score --> Strictness{Passes Strictness Filter?}
    Strictness -->|No| Drop[Drop Paper]
    Strictness -->|Yes| Chunk[Recursive Character Splitter]
    
    Chunk --> Embed_Docs[Embed Document Chunks]
    Embed_Docs --> Store[(ChromaDB Vector Store)]
    Store --> End([Ready for Chat])

    style Start fill:#4F46E5,stroke:#fff,stroke-width:2px,color:#fff
    style Store fill:#10B981,stroke:#fff,stroke-width:2px,color:#fff
```

**Process Description:**
*   **Keyword Optimization:** The raw topic is translated by LLaMA into optimized search strings (removing boolean operators) to improve API hit rates.
*   **Parallel Fetching:** The system pings academic databases, pulling full PDFs from arXiv when possible, and rich XML abstracts from PubMed.
*   **Relevance Filtering:** To prevent hallucinations, the system runs a cosine similarity check between the ingested documents and the user's *original* intent. Papers falling below the standard deviation threshold (adjusted by the UI slider) are dropped.
*   **Vectorization:** Surviving documents are chunked (1500 characters, 100 overlap) and embedded via `all-MiniLM-L6-v2` into ChromaDB.

### 2. RAG Retrieval & Chat Workflow
This workflow triggers when a user submits a question in the chat interface.

```mermaid
graph TD
    Start([User Asks Question]) --> History[Append to Session History]
    History --> Embed[Embed Question Query]
    
    Embed --> Retrieve[(ChromaDB)]
    Retrieve -->|Top K=6 Chunks| Grouping[Group Chunks by Source Title]
    
    Grouping --> Prompt[Inject into Prompt Template]
    Prompt --> LLM{Groq LLaMA-3.3-70b}
    
    LLM --> Format[Format Answer with BibTeX Citations]
    Format --> Render[Display to User]
    
    Render --> AutoArchive{Topic Changed/Reset?}
    AutoArchive -->|Yes| Archive[(Save to chat_sessions_archive.json)]
    AutoArchive -->|No| Wait([Wait for Next Query])

    style Start fill:#4F46E5,stroke:#fff,stroke-width:2px,color:#fff
    style LLM fill:#F59E0B,stroke:#fff,stroke-width:2px,color:#fff
```

**Process Description:**
*   **Source Grouping:** A critical step where retrieved vector chunks are recombined under their original source titles. This prevents the LLM from confusing experimental results between different papers.
*   **Strict Generation:** The LLM is given strict instructions to ground its response *only* in the provided chunks and to list the specific sources used.
*   **Persistence:** Responses are written to an active session JSON. If the system is reset or a new topic is searched, the current log is archived.

---

## 🎨 UI/UX Redesign Strategy

The current application relies on Streamlit's default components hacked with custom CSS. To match the visual quality of the provided `index.html` (Tailwind), a structural UI upgrade is required.

### Current Layout Limitations
*   **State-Reload Flickering:** Streamlit re-runs the entire Python script on every input, causing visual lag and jumping.
*   **Rigid Sidebars:** The native Streamlit sidebar collapses entirely on mobile, hiding critical pipeline status indicators.
*   **Monolithic Input:** The standard `st.chat_input` is locked to the bottom and lacks support for multi-line resizing or inline attachments (like a local PDF upload button).

### Structural & Accessibility Improvements
1.  **Visual Hierarchy & Grouping:** 
    *   Group search parameters (Topic, Years, Strictness) into a dedicated "Search Card."
    *   Separate system status (Vector DB count, Embedding model) into a non-interactive "Telemetry Card" so users know exactly what the LLM is reading.
2.  **Navigation & Export Placement:** Move the BibTeX generation and Markdown Export buttons to a fixed header bar above the chat, making them contextually visible only when a session is active.
3.  **Responsive Behavior:** Hide the settings sidebar on mobile behind a hamburger menu (`fa-bars`), but keep the floating chat input easily reachable at the thumb level.
4.  **Accessibility (a11y):**
    *   **Color Contrast:** Ensure the Indigo primary (`#4F46E5`) against white meets WCAG AA standards (4.5:1 contrast).
    *   **Keyboard Navigation:** Add `tabindex` and focus rings (`focus:ring-2 focus:ring-primary`) to the input textarea and send button.
    *   **Screen Readers:** Include `aria-labels` on icon-only buttons (e.g., `<button aria-label="Upload PDF">...</button>`).

### Interface Wireframes

**BEFORE: Current Streamlit UI Structure**
```text
+----------------------+------------------------------------------------+
| Sidebar (Deep Beige) | Main Canvas (Light Beige)                      |
|                      |                                                |
| [Reset Button]       |  ===========================================   |
|                      |  # The Research Log                            |
| Topic: [________]    |  A Literature Review Companion                 |
| Years: [2020][2026]  |  ===========================================   |
| Max Papers: [ v ]    |                                                |
| Strictness: [---O--] |  Current Entry - CRISPR gene editing           |
|                      |                                                |
| [x] arXiv [ ] PubMed |  |------------------------------------------|  |
|                      |  | |User| What are the mechanisms?          |  |
| --- EXPORT ---       |  |------------------------------------------|  |
| [BibTeX Gen]         |                                                |
| [Fetch & Process]    |  |------------------------------------------|  |
|                      |  | | AI | Based on the sources...           |  |
| --- ARCHIVE ---      |  |------------------------------------------|  |
| > Session 1          |                                                |
| > Session 2          |  [ Ask a question...                      ] >  |
+----------------------+------------------------------------------------+
```

**AFTER: Proposed Tailwind Glassmorphic Structure**
```text
+----------------------+------------------------------------------------+
| Fixed Nav (White)    | Main Chat (Slate-50)               [Export v]  |
| (Icon) Research RAG  |------------------------------------------------|
|                      |                                                |
| 1. FIND PAPERS       |             [ AI Analytics Icon ]              |
| Topic [__________]   |             Analyze Your Literature            |
| Filters [^]          |                                                |
| (Fetch Button)       |                                                |
|                      |                             +----------------+ |
| 2. SYSTEM STATUS     |                             | User message   | |
| [v] DB Ready (10)    |                             +----------------+ |
| [i] all-MiniLM       |                                                |
|                      | +--------------------------------------------+ |
|                      | | AI response with markdown formatting...    | |
|                      | |                                            | |
|                      | | Sources: [Paper 1] [Paper 2]               | |
|                      | +--------------------------------------------+ |
|                      |                                                |
| [User Profile]       | [ (Clip) Ask a question... (auto-resizing) ^ ] |
+----------------------+------------------------------------------------+
```

---

## 💻 Implementation Notes

### Transitioning the UI
To fully realize the Tailwind UI design, consider decoupling the architecture:
1.  **Backend:** Convert `app.py` into a **FastAPI** application. Wrap the `fetch_and_download_papers` and LangChain query chain into API routes (e.g., `POST /api/chat`).
2.  **Frontend:** Serve the `index.html` static file. Use Vanilla JavaScript or React to handle state, using `fetch()` to post messages to the FastAPI backend and dynamically render the chat bubbles without full-page reloads.

---

## 📄 License

This project is licensed under the MIT License - see below for details.

```text
MIT License

Copyright (c) 2026

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
