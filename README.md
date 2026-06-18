# 📄 RAG Chatbot — Chat with Your Documents

**Live Demo:** https://rag-chatbot-cnrnubikxjlywztw3kpdjl.streamlit.app

A conversational AI chatbot that answers questions grounded in your own PDF documents, built from scratch using Retrieval-Augmented Generation (RAG).

---

## Features

- Upload multiple PDFs via the sidebar
- Conversational memory — remembers context across turns
- Reranking for more precise, relevant answers
- Source attribution — see exactly which document each answer came from
- Clear and re-index documents anytime

---

##  Tech Stack

| Component | Technology |
|---|---|
| Framework | LangChain |
| LLM | Groq (Llama 3.1) |
| Embeddings | HuggingFace (all-MiniLM-L6-v2) |
| Vector Store | FAISS |
| Reranking | Flashrank |
| UI | Streamlit |
| Language | Python |

---

##  Run Locally

1. Clone the repo
```bash
   git clone https://github.com/Afifarizvi/rag-chatbot.git
   cd rag-chatbot
```

2. Create a virtual environment and install dependencies
```bash
   python3 -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
```

3. Add your API key to a `.env` file
GROQ_API_KEY=your_key_here

4. Run the app
```bash
   cd app
   streamlit run chat.py
```

---

## Architecture

**Ingestion pipeline:** PDF → chunks → embeddings → FAISS vector store

**Query pipeline:** User query → embed → similarity search → rerank → LLM → answer with sources

---

## Author

Built by [Afifa Rizvi](https://github.com/Afifarizvi) — MSc IT student exploring AI/ML and GenAI.