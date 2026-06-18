import streamlit as st
from retriever import build_chain

st.set_page_config(page_title="RAG Chatbot", page_icon="📄")
st.markdown("""
<style>
    /* Overall page padding */
    .main .block-container {
        padding-top: 2rem;
        max-width: 900px;
    }

    /* Title styling */
    h1 {
        font-weight: 700;
        color: #1a1a2e;
        margin-bottom: 0.5rem;
    }

    /* Sidebar styling */
    section[data-testid="stSidebar"] {
        background-color: #f7f7fb;
        border-right: 1px solid #e0e0e8;
    }

    section[data-testid="stSidebar"] h2 {
        font-size: 1.1rem;
        font-weight: 600;
        color: #4a4a6a;
    }

    /* Chat message bubbles */
    [data-testid="stChatMessage"] {
        background-color: #ffffff;
        border-radius: 16px;
        padding: 12px 18px;
        margin-bottom: 12px;
        box-shadow: 0 1px 3px rgba(0,0,0,0.06);
        border: 1px solid #ececf4;
    }

    /* User message - different background */
    [data-testid="stChatMessage"]:has(img[alt="user avatar"]) {
        background-color: #eef2ff;
    }

    /* Sources expander */
    [data-testid="stExpander"] {
        border-radius: 12px;
        border: 1px solid #e5e5ef;
        background-color: #fafafe;
    }

    /* Chat input */
    [data-testid="stChatInput"] {
        border-radius: 14px;
    }

    /* Buttons */
    .stButton button {
        border-radius: 10px;
        font-weight: 500;
        background-color: #6366f1;
        color: white;
        border: none;
    }

    .stButton button:hover {
        background-color: #4f46e5;
    }

    /* Success/info boxes */
    .stAlert {
        border-radius: 10px;
    }
</style>
""", unsafe_allow_html=True)
st.title("📄 Chat with your docs")
st.caption("Upload PDFs and ask questions — answers are grounded in your documents.")

import os
from ingest import ingest

st.sidebar.header("Upload a document")
uploaded_file = st.sidebar.file_uploader("Choose a PDF", type="pdf")

if uploaded_file is not None:
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    docs_dir = os.path.join(base_dir, "docs")
    os.makedirs(docs_dir, exist_ok=True)
    save_path = os.path.join(docs_dir, uploaded_file.name)
    with open(save_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    st.sidebar.success(f"Saved {uploaded_file.name}")

    if st.sidebar.button("Process document"):
        with st.spinner("Processing document... this may take a minute"):
            ingest()
        st.cache_resource.clear()
        st.sidebar.success("Done! You can now ask questions about this document.")
        st.rerun()
    st.sidebar.divider()
    if st.sidebar.button("Clear all documents", type="secondary"):
        
        import shutil

        # Delete all files in docs/
        docs_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs")
        for f in os.listdir(docs_path):
            file_path = os.path.join(docs_path, f)
        if os.path.isfile(file_path):
            os.remove(file_path)

        # Delete the vector store folder
        vectorstore_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "vectorstore")
        if os.path.exists(vectorstore_path):
            shutil.rmtree(vectorstore_path)
            os.makedirs(vectorstore_path)
        st.cache_resource.clear()
        st.session_state.messages = []
        st.sidebar.success("Cleared all documents and vector store!")
        st.rerun()
        
    st.sidebar.divider()
    # Show list of indexed documents
    st.sidebar.subheader("📚 Indexed documents")
    docs_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs")
    pdf_files = [f for f in os.listdir(docs_path) if f.endswith(".pdf")]

    if pdf_files:
        for pdf in pdf_files:
            st.sidebar.markdown(f"📄 {pdf}")
        else:
            st.sidebar.caption("No documents uploaded yet.")

@st.cache_resource
def get_chain():
    return build_chain()

retriever, chain = get_chain()

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

query = st.chat_input("Ask something about your documents...")

if query:
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.write(query)

    with st.chat_message("assistant"):
        # Build chat history in LangChain message format
        from langchain_core.messages import HumanMessage, AIMessage
    
        chat_history = []
        for msg in st.session_state.messages[:-1]:  # exclude the current question
            if msg["role"] == "user":
                chat_history.append(HumanMessage(content=msg["content"]))
            else:
                chat_history.append(AIMessage(content=msg["content"]))

        with st.spinner("Thinking..."):
            result = chain({"question": query, "chat_history": chat_history})
            answer = result["answer"]
            docs = result["source_documents"]
        st.write(answer)
        st.session_state.messages.append({"role": "assistant", "content": answer})

        with st.expander("📎 Sources"):
            seen_sources = []
            for doc in docs:
                source = doc.metadata.get("source", "unknown")
                filename = os.path.basename(source)
                clean_text = doc.page_content.replace('\x95', '•').replace('\uf0a8', '•')

                st.markdown(f"**📄 {filename}**")
                st.caption(clean_text[:300] + "...")
                st.divider()

                if filename not in seen_sources:
                    seen_sources.append(filename)

            if seen_sources:
                st.markdown("**Answer sourced from:** " + ", ".join(seen_sources))
