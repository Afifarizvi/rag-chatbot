import os
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from dotenv import load_dotenv

load_dotenv()

def build_chain():
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    index_path = "../vectorstore/index.faiss"
    if not os.path.exists(index_path):
        return None, None

    vectorstore = FAISS.load_local(
        "../vectorstore/",
        embeddings,
        allow_dangerous_deserialization=True
    )
    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

    llm = ChatGroq(model="llama-3.1-8b-instant", temperature=0.3)

    # Step A: Rewrite the question using chat history for better retrieval
    condense_prompt = ChatPromptTemplate.from_messages([
        ("system", "Given the chat history and a follow-up question, rewrite the "
                    "follow-up question to be a standalone question that includes "
                    "any necessary context from the history. If it's already standalone, "
                    "return it unchanged. Only output the rewritten question, nothing else."),
        MessagesPlaceholder("chat_history"),
        ("human", "{question}")
    ])

    condense_chain = condense_prompt | llm | StrOutputParser()

    # Step B: Answer using retrieved context + chat history
    answer_prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a helpful assistant answering questions based on the "
                    "provided context. If the answer isn't in the context, say so.\n\n"
                    "Context:\n{context}"),
        MessagesPlaceholder("chat_history"),
        ("human", "{question}")
    ])

    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    def get_answer(inputs):
        chat_history = inputs.get("chat_history", [])
        question = inputs["question"]

        # Rewrite question using history (skip if no history)
        if chat_history:
            standalone_question = condense_chain.invoke({
                "chat_history": chat_history,
                "question": question
            })
        else:
            standalone_question = question

        # Retrieve using the standalone question
        docs = retriever.invoke(standalone_question)

        # Rerank for better relevance
        try:
            from flashrank import Ranker, RerankRequest
            ranker = Ranker(model_name="ms-MARCO-MiniLM-L-12-v2")
            passages = [{"id": i, "text": doc.page_content} for i, doc in enumerate(docs)]
            rerank_request = RerankRequest(query=standalone_question, passages=passages)
            reranked = ranker.rerank(rerank_request)
            top_ids = [r["id"] for r in reranked[:3]]
            docs = [docs[i] for i in top_ids]
        except Exception:
            pass  # fallback to original docs if reranking fails

        context = format_docs(docs)

        # Generate final answer
        answer = (answer_prompt | llm | StrOutputParser()).invoke({
            "context": context,
            "chat_history": chat_history,
            "question": question
        })

        return {"answer": answer, "source_documents": docs}

    return retriever, get_answer
