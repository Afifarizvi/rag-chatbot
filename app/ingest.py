from langchain_community.document_loaders import PyMuPDFLoader, DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

def ingest():
    print("Loading documents...")
    loader = DirectoryLoader("../docs/", glob="**/*.pdf", loader_cls=PyMuPDFLoader)
    documents = loader.load()

    if not documents:
        print("No PDFs found in docs/ folder. Add some PDFs and try again.")
        return

    print(f"Loaded {len(documents)} pages. Splitting into chunks...")
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = splitter.split_documents(documents)

    print(f"Created {len(chunks)} chunks. Generating embeddings...")
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    print("Saving to vector store...")
    vectorstore = FAISS.from_documents(chunks, embeddings)
    vectorstore.save_local("../vectorstore/")

    print(f"Done! {len(chunks)} chunks indexed and saved.")

if __name__ == "__main__":
    ingest()
