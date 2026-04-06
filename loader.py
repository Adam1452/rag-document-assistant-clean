import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter


def chunk_pdf(file_path):
    loader = PyPDFLoader(file_path)
    docs = loader.load()

    filename = os.path.basename(file_path)
    for doc in docs:
        doc.metadata["source"] = filename

    splitter = RecursiveCharacterTextSplitter(chunk_size = 1200, chunk_overlap = 200)
    chunks = splitter.split_documents(docs)

    for chunk in chunks:
        chunk.metadata["source"] = filename
        
    return chunks
