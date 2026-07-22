import os
import tempfile

import streamlit as st
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_groq import ChatGroq

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

# ============================================================
# Load Environment Variables
# ============================================================

load_dotenv()

groq_api_key = os.getenv("GROQ_API_KEY")

os.environ["LANGCHAIN_API_KEY"] = os.getenv("LANGCHAIN_API_KEY", "")
os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_PROJECT"] = os.getenv("LANGCHAIN_PROJECT", "PDF-RAG-Chatbot")

# ============================================================
# Streamlit Configuration
# ============================================================

st.set_page_config(page_title="PDF Chatbot", page_icon="📄")

st.title("📄 PDF Chatbot")
st.write("Upload a PDF and ask questions about it.")

# ============================================================
# Load LLM
# ============================================================

llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    groq_api_key=groq_api_key,
    temperature=0.5,
)

# ============================================================
# Embedding Model
# ============================================================

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# ============================================================
# Prompt
# ============================================================

prompt = ChatPromptTemplate.from_template(
    """
You are a helpful AI assistant.

Answer the user's question only from the provided context.

If the answer is not present in the context, say:

"I couldn't find the answer in the uploaded PDF."

Context:
{context}

Question:
{question}
"""
)

# ============================================================
# Function: Split Documents
# ============================================================


def split_documents(documents):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
    )

    return splitter.split_documents(documents)


# ============================================================
# Session State
# ============================================================

if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None

if "messages" not in st.session_state:
    st.session_state.messages = []

# ============================================================
# Upload PDF
# ============================================================

uploaded_pdf = st.file_uploader(
    "Upload your PDF",
    type="pdf",
)

# ============================================================
# Process PDF
# ============================================================

if uploaded_pdf is not None and st.session_state.vectorstore is None:

    with st.spinner("Processing PDF..."):

        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
            tmp_file.write(uploaded_pdf.read())
            temp_pdf_path = tmp_file.name

        loader = PyPDFLoader(temp_pdf_path)
        documents = loader.load()

        chunks = split_documents(documents)

        vectorstore = Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
        )

        st.session_state.vectorstore = vectorstore

        os.remove(temp_pdf_path)

    st.success("PDF processed successfully!")

# ============================================================
# Display Chat History
# ============================================================

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# ============================================================
# Ask Question
# ============================================================

question = st.chat_input("Ask a question about your PDF...")

if question:

    if st.session_state.vectorstore is None:
        st.warning("Please upload a PDF first.")
        st.stop()

    st.session_state.messages.append(
        {
            "role": "user",
            "content": question,
        }
    )

    with st.chat_message("user"):
        st.markdown(question)

    retriever = st.session_state.vectorstore.as_retriever(
        search_kwargs={"k": 4}
    )

    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    chain = (
        {
            "context": retriever | format_docs,
            "question": RunnablePassthrough(),
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    with st.chat_message("assistant"):

        with st.spinner("Thinking..."):

            answer = chain.invoke(question)

            st.markdown(answer)

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer,
        }
    )