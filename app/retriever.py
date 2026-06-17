import os
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv

load_dotenv()

base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
vectorstore_dir = os.path.join(base_dir, "vectorstore")

def build_chain():
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    index_path = os.path.join(vectorstore_dir, "index.faiss")
    if not os.path.exists(index_path):
        return None, None

    vectorstore = FAISS.load_local(
        vectorstore_dir,
        embeddings,
        allow_dangerous_deserialization=True
    )
    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

    llm = ChatGroq(model="llama-3.1-8b-instant", temperature=0.3)

    condense_prompt = ChatPromptTemplate.from_messages([
        ("system", "Given the chat history and a follow-up question, rewrite it "
                   "as a standalone question. Only output the rewritten question."),
        MessagesPlaceholder("chat_history"),
        ("human", "{question}")
    ])
    condense_chain = condense_prompt | llm | StrOutputParser()

    answer_prompt = ChatPromptTemplate.from_messages([
        ("system", "Answer the question based only on the context below. "
                   "If the answer isn't in the context, say so.\n\nContext:\n{context}"),
        MessagesPlaceholder("chat_history"),
        ("human", "{question}")
    ])

    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    def get_answer(inputs):
        chat_history = inputs.get("chat_history", [])
        question = inputs["question"]

        standalone_question = condense_chain.invoke({
            "chat_history": chat_history,
            "question": question
        }) if chat_history else question

        docs = retriever.invoke(standalone_question)

        try:
            from flashrank import Ranker, RerankRequest
            ranker = Ranker(model_name="ms-MARCO-MiniLM-L-12-v2")
            passages = [{"id": i, "text": doc.page_content} for i, doc in enumerate(docs)]
            reranked = ranker.rerank(RerankRequest(query=standalone_question, passages=passages))
            top_ids = [r["id"] for r in reranked[:3]]
            docs = [docs[i] for i in top_ids]
        except Exception:
            pass

        context = format_docs(docs)
        answer = (answer_prompt | llm | StrOutputParser()).invoke({
            "context": context,
            "chat_history": chat_history,
            "question": question
        })

        return {"answer": answer, "source_documents": docs}

    return retriever, get_answer
