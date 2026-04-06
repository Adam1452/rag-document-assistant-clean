from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains.retrieval import create_retrieval_chain


def build_rag_chain(retriever):
    llm = ChatOpenAI(model="gpt-4o-mini")
    prompt = ChatPromptTemplate.from_template("""
    You must answer using only the provided context.

    If the context contains enough information to answer, answer clearly and briefly.
    If the context does not contain enough information, respond exactly with:
    "I could not find it in the documents."

    Do not use outside knowledge.
    Do not guess.

    Context:
    {context}

    Question:
    {input}
    """)
    qa_chain = create_stuff_documents_chain(llm, prompt)
    rag_chain = create_retrieval_chain(retriever, qa_chain)
    return rag_chain