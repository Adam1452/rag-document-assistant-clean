from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings

CHROMA_PATH = "chroma_db"

def build_vectorstore(chunks):
    embeddings = OpenAIEmbeddings()
    vectordb = Chroma.from_documents(documents= chunks, embedding = embeddings, persist_directory = CHROMA_PATH)
    return vectordb

def load_vectorstore():
    embeddings = OpenAIEmbeddings()
    vectordb = Chroma(persist_directory=CHROMA_PATH, embedding_function=embeddings)
    return vectordb

def get_retriever(vectordb, filter_doc = None):
    return vectordb.as_retriever(
        search_kwargs ={
            "k": 6,
            "filter": {"source" : filter_doc}}
    )




