# ThesisForge 🎓

A hallucination-resistant Retrieval-Augmented Generation (RAG) pipeline designed for rigorous academic research and literature reviews. 

Unlike standard chat interfaces that summarize generic web data, ThesisForge acts as a strict "bouncer," dynamically fetching open-access papers from arXiv (and PubMed), running them through a strict relevance filter, and forcing the LLM to cite its sources directly using a local vector database.

## ✨ Core Features

* **LLM Keyword Extraction:** Automatically distills complex natural language research questions into optimized search queries.
* **Algorithmic Relevance Filtering:** Uses dynamic statistical floors (e.g., a strict 0.35 cosine similarity cutoff) to identify and discard off-topic or low-quality papers *before* they enter the database.
* **Hallucination Resistance:** Prompts are engineered to force the LLM to attribute every claim, number, and technique to a specific source file, or admit when the data is missing.
* **Automated BibTeX Generation:** Instantly generates formal academic citations for all papers currently in the active vector database.
* **Markdown Export:** Download full Q&A sessions as clean `.md` files to drop straight into your thesis drafts or reports.
* **Session Archiving:** Automatically saves past research topics and their corresponding chats for easy reference.

## 🛠️ Tech Stack

* **Frontend:** Streamlit
* **LLM / Inference:** Groq (`llama-3.3-70b-versatile`)
* **Vector Database:** ChromaDB
* **Orchestration:** LangChain
* **Embeddings:** HuggingFace (`all-MiniLM-L6-v2`)

## 🚀 Quick Start

**1. Clone the repository**
`git clone https://github.com/yourusername/ThesisForge.git`
`cd ThesisForge`

**2. Install dependencies**
`pip install -r requirements.txt`

**3. Set up your environment variables**
Create a `.env` file in the root directory and add your Groq API key:
`GROQ_API_KEY=your_api_key_here`

**4. Run the application**
`streamlit run app.py`

## 📖 Usage

1. Enter your specific research topic in the sidebar (e.g., *FinFET SRAM subthreshold leakage modeling*).
2. Toggle your data sources (arXiv for CS/EE/Math, PubMed for Bio/Med).
3. Set your relevance filter strictness.
4. Click **Fetch & Process**. The system will download, chunk, and index only the highly relevant papers.
5. Ask specific, highly technical questions in the chat interface to get cited answers.
