# RAG Chatbot 📄
🚀 **Live Demo:** https://rag-chatbot-cnrnubikxjlywztw3kpdjl.streamlit.app

A conversational AI chatbot that answers questions from your PDF documents using Retrieval-Augmented Generation (RAG).

## Features
- 📁 Upload multiple PDFs via the sidebar
- 🧠 Conversational memory across turns
- 🔍 Reranking for better answer quality
- 📎 Source attribution for every answer
- 🗑️ Clear and re-index documents anytime

## Tech Stack
Python, LangChain, FAISS, HuggingFace Embeddings, Groq (Llama 3), Streamlit

## Setup
1. Clone the repo
2. Create a virtual environment and install dependencies:
   pip install -r requirements.txt
3. Add your API key to .env:
   GROQ_API_KEY=your_key_here
4. Run the app:
   cd app && streamlit run chat.py