import os
from langchain_community.document_loaders import PyMuPDFLoader, DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
docs_dir = os.path.join(base_dir, "docs")
vectorstore_dir = os.path.join(base_dir, "vectorstore")

def ingest():
    os.makedirs(docs_dir, exist_ok=True)
    os.makedirs(vectorstore_dir, exist_ok=True)

    print("Loading documents...")
    loader = DirectoryLoader(docs_dir, glob="**/*.pdf", loader_cls=PyMuPDFLoader)
    documents = loader.load()

    if not documents:
        print("No PDFs found.")
        return

    print(f"Loaded {len(documents)} pages. Splitting...")
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = splitter.split_documents(documents)

    print(f"Created {len(chunks)} chunks. Embedding...")
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    print("Saving to vector store...")
    vectorstore = FAISS.from_documents(chunks, embeddings)
    vectorstore.save_local(vectorstore_dir)
    print(f"Done! {len(chunks)} chunks indexed.")

if __name__ == "__main__":
    ingest()
