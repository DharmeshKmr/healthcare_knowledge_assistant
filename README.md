# Healthcare Knowledge Assistant

An **AI-Driven Healthcare Knowledge Retrieval System** built with **Retrieval-Augmented Generation (RAG)**, **conversational memory**, **Gemini Flash**, **Sentence Transformers** (or free Gemini embeddings), **ChromaDB**, and a **Chainlit** chat interface.

## Features
- **Conversational Memory**: Automatically contextualizes follow-up questions using prior turns in the session.
- **Three Answer Detail Modes**: Switch seamlessly between **Concise**, **Comprehensive**, and **Detailed** modes via Chat Profiles or the live Settings widget.
- **Bulleted Clinical Output**: Every answer is formatted in clean, scannable bullet points with inline source citations.
- **Evidence Verification**: Retrieved passages from your medical textbooks appear as clickable side-panel citations with document names and page numbers.
- **Free-Tier Friendly**: Uses `gemini-2.5-flash` for generation and local `sentence-transformers/all-MiniLM-L6-v2` embeddings by default (with an option to switch to Gemini embeddings in `.env`).

## Project Structure
```text
healthcare_knowledge_assistant/
├── .chainlit/
│   └── config.toml          # App title, medical teal theme, and UI settings
├── data/
│   └── README.txt           # Place your medical PDFs here (Harrison's, Pharmacology, etc.)
├── app.py                   # Chainlit UI, profiles, starters, settings, and chat loop
├── rag_pipeline.py          # Embeddings, Gemini Flash LLM, memory rewriting, retrieval, and streaming
├── ingest.py                # PDF loader, text chunker, and ChromaDB indexer
├── chainlit.md              # Attractive welcome screen displayed on startup
├── requirements.txt         # Python dependencies
├── .env.example             # Environment variable template
└── README.md                # Setup and usage instructions
```

## Quick Start

### 1. Create a Virtual Environment & Install Dependencies
```bash
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS / Linux:
source venv/bin/activate

pip install -r requirements.txt
```

### 2. Configure Environment Variables
Copy `.env.example` to `.env` and add your free Google Gemini API key (from [Google AI Studio](https://aistudio.google.com/apikey)):
```bash
cp .env.example .env
```
Edit `.env`:
```env
GOOGLE_API_KEY=your_actual_gemini_api_key
LLM_MODEL=gemini-2.5-flash
EMBEDDING_PROVIDER=sentence_transformer
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
```
*(Optional: Set `EMBEDDING_PROVIDER=gemini` and `EMBEDDING_MODEL=models/text-embedding-004` to use free Gemini embeddings instead of local Sentence Transformers.)*

### 3. Add Medical PDFs & Run Ingestion
Place your medical PDFs (e.g., *Harrison's Principles of Internal Medicine*, *General Principles of Pharmacology*) inside the `data/` folder, then run:
```bash
python ingest.py
```
This creates a persistent `vectorstore/` folder containing the indexed chunks.

### 4. Launch the Chainlit UI
```bash
chainlit run app.py -w
```
Open the local URL shown in your terminal (default: `http://localhost:8000`).
