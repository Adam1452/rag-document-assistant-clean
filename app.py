import os
import streamlit as st
from langchain_core.messages import HumanMessage, AIMessage
from dotenv import load_dotenv
from loader import chunk_pdf
from vectorstore import build_vectorstore, load_vectorstore, get_retriever, CHROMA_PATH
from chain import build_rag_chain

load_dotenv()


st.set_page_config(page_title="Document Assistant", page_icon="🤖")
st.title("Document Assistant")

DATA_DIR = "data"

uploaded_files = st.file_uploader("Upload PDFs", type="pdf", accept_multiple_files=True)

if uploaded_files:
    if st.button("Add to assistant"):
        new_files_added = False
        for uploaded_file in uploaded_files:
            save_path = os.path.join(DATA_DIR, uploaded_file.name)
            if not os.path.exists(save_path):
                try:
                    with open(save_path, "wb") as f:
                        f.write(uploaded_file.getbuffer())

                    new_chunks = chunk_pdf(save_path)
                    vectordb = load_vectorstore()
                    vectordb.add_documents(new_chunks)
                    st.success(f"{uploaded_file.name} added!")
                    new_files_added = True
                except Exception as e:
                    st.error(f"Could not process {uploaded_file.name}. Make sure it's a valid PDF.")
        
        if new_files_added:
            st.cache_resource.clear()
            st.rerun()


pdf_files = []
for f in os.listdir(DATA_DIR):
    if f.endswith(".pdf"):
        pdf_files.append(f)

selected_doc = st.selectbox(
    "Filter by document",
    pdf_files
)

st.caption(f"Currently looking at the document: {selected_doc}")

if "chat_histories" not in st.session_state:
    st.session_state.chat_histories = {}

if selected_doc not in st.session_state.chat_histories:
    st.session_state.chat_histories[selected_doc] = []

chat_history = st.session_state.chat_histories[selected_doc]

@st.cache_resource
def get_vectordb(pdf_files):
    if not os.path.exists(CHROMA_PATH):
        all_chunks = []
        for pdf in pdf_files:
            file_path = os.path.join(DATA_DIR, pdf)
            all_chunks.extend(chunk_pdf(file_path))
        return build_vectorstore(all_chunks)
    return load_vectorstore()

vectordb = get_vectordb(tuple(pdf_files))

retriever = get_retriever(vectordb, selected_doc)
rag_chain = build_rag_chain(retriever)





for message in chat_history:
    if isinstance(message, HumanMessage):
        with st.chat_message("Human"):
            st.markdown(message.content)
    else:
        with st.chat_message("AI"):
            st.markdown(message.content)



user_query = st.chat_input("Ask a question about your document...")
if user_query is not None and user_query != "":
    chat_history.append(HumanMessage(content=user_query))

    with st.chat_message("User"):
        st.markdown(user_query)

    with st.chat_message("AI"):
        try:
            result = rag_chain.invoke({"input": user_query})
            ai_response = result["answer"]
            st.markdown(ai_response)

            sources = set()
            for doc in result["context"]:
                page = doc.metadata.get("page","?")
                sources.add(f"p. {page + 1}")

            if sources:
                st.caption(f"Sources: {', '.join(sorted(sources))}")
        except Exception as e:
            ai_response = "Something went wrong while answering your question. Please try again."
            st.markdown(ai_response)
        

    chat_history.append(AIMessage(content=ai_response))
