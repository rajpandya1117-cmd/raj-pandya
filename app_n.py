
import os
import tempfile
import hashlib
import streamlit as st

from dotenv import load_dotenv

from langchain_classic.chains import (
    create_history_aware_retriever,
    create_retrieval_chain
)

from langchain_classic.chains.combine_documents import (
    create_stuff_documents_chain
)

from langchain_chroma import Chroma
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader

load_dotenv()

# --------------------------------------------------
# Streamlit Configuration
# --------------------------------------------------

st.set_page_config(
    page_title="Conversational RAG with PDF",
    page_icon="📚",
    layout="wide"
)

st.title("📚 Conversational RAG with PDF")
st.write("Upload PDF documents and ask questions with chat history.")

# --------------------------------------------------
# Session State
# --------------------------------------------------

if "store" not in st.session_state:
    st.session_state.store = {}

if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None

if "rag_chain" not in st.session_state:
    st.session_state.rag_chain = None

if "processed_files" not in st.session_state:
    st.session_state.processed_files = None

if "messages" not in st.session_state:
    st.session_state.messages = []

# --------------------------------------------------
# API Key
# --------------------------------------------------

api_key = st.text_input(
    "Enter your Groq API Key",
    type="password",
    value=os.getenv("GROQ_API_KEY", "")
)

# --------------------------------------------------
# Embedding Model
# --------------------------------------------------

@st.cache_resource
def get_embeddings():
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

# --------------------------------------------------
# LLM
# --------------------------------------------------

def get_llm(api_key):
    return ChatGroq(
        groq_api_key=api_key,
        model_name="openai/gpt-oss-120b",
        temperature=0
    )

# --------------------------------------------------
# Chat History Management
# --------------------------------------------------

def get_session_history(session_id: str) -> BaseChatMessageHistory:

    if session_id not in st.session_state.store:
        st.session_state.store[session_id] = ChatMessageHistory()

    return st.session_state.store[session_id]

# --------------------------------------------------
# PDF Processing
# --------------------------------------------------

def process_pdfs(uploaded_files):

    documents = []

    with tempfile.TemporaryDirectory() as temp_dir:

        for uploaded_file in uploaded_files:

            file_path = os.path.join(
                temp_dir,
                uploaded_file.name
            )

            with open(file_path, "wb") as f:
                f.write(uploaded_file.getvalue())

            loader = PyPDFLoader(file_path)

            docs = loader.load()

            documents.extend(docs)

    if not documents:
        raise ValueError("No readable content found in uploaded PDFs.")

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    splits = text_splitter.split_documents(documents)

    if not splits:
        raise ValueError("No text chunks were extracted from the PDFs.")

    embeddings = get_embeddings()

    vectorstore = Chroma.from_documents(
        documents=splits,
        embedding=embeddings
    )

    return vectorstore

# --------------------------------------------------
# Build RAG Chain
# --------------------------------------------------

def create_rag_chain(llm, retriever):

    contextualize_q_system_prompt = (
        "Given a chat history and the latest user question "
        "which might reference context in the chat history, "
        "formulate a standalone question which can be understood "
        "without the chat history. Do NOT answer the question. "
        "Return the original question if no reformulation is needed."
    )

    contextualize_q_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", contextualize_q_system_prompt),
            MessagesPlaceholder(variable_name="chat_history"),
            ("human", "{input}")
        ]
    )

    history_aware_retriever = create_history_aware_retriever(
        llm,
        retriever,
        contextualize_q_prompt
    )

    system_prompt = (
        "You are an assistant for question-answering tasks. "
        "Use the retrieved context to answer the question. "
        "If the answer is not available in the context, "
        "clearly say that you do not know. "
        "Do not make up information. "
        "Keep your answer concise and within three sentences.\n\n"
        "Retrieved context:\n{context}"
    )

    qa_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_prompt),
            MessagesPlaceholder(variable_name="chat_history"),
            ("human", "{input}")
        ]
    )

    question_answer_chain = create_stuff_documents_chain(
        llm,
        qa_prompt
    )

    rag_chain = create_retrieval_chain(
        history_aware_retriever,
        question_answer_chain
    )

    conversational_rag_chain = RunnableWithMessageHistory(
        rag_chain,
        get_session_history,
        input_messages_key="input",
        history_messages_key="chat_history",
        output_messages_key="answer"
    )

    return conversational_rag_chain

# --------------------------------------------------
# Sidebar
# --------------------------------------------------

with st.sidebar:

    st.header("⚙️ Settings")

    session_id = st.text_input(
        "Session ID",
        value="default_session"
    )

    if st.button("Clear Chat History"):

        st.session_state.store[session_id] = ChatMessageHistory()

        st.session_state.messages = []

        st.rerun()

    if st.button("Reset PDF Database"):

        st.session_state.vectorstore = None
        st.session_state.rag_chain = None
        st.session_state.processed_files = None
        st.session_state.store = {}
        st.session_state.messages = []

        st.rerun()

# --------------------------------------------------
# PDF Upload
# --------------------------------------------------

uploaded_files = st.file_uploader(
    "Upload PDF Documents",
    type=["pdf"],
    accept_multiple_files=True
)

if uploaded_files and api_key:

    file_signature = hashlib.md5(
        "".join(
            f"{f.name}:{hashlib.md5(f.getvalue()).hexdigest()}"
            for f in uploaded_files
        ).encode()
    ).hexdigest()

    if file_signature != st.session_state.processed_files:

        with st.spinner("Processing PDF documents..."):

            try:

                st.session_state.vectorstore = process_pdfs(
                    uploaded_files
                )

                st.session_state.processed_files = file_signature

                st.session_state.rag_chain = None
                st.session_state.store = {}
                st.session_state.messages = []

                st.success("PDF documents processed successfully!")

            except Exception as e:

                st.error(f"PDF processing error: {e}")

# --------------------------------------------------
# Create Conversational RAG
# --------------------------------------------------

if st.session_state.vectorstore is not None and api_key:

    if st.session_state.rag_chain is None:

        try:

            llm = get_llm(api_key)

            retriever = st.session_state.vectorstore.as_retriever(
                search_kwargs={"k": 4}
            )

            st.session_state.rag_chain = create_rag_chain(
                llm,
                retriever
            )

        except Exception as e:

            st.error(f"RAG initialization error: {e}")

# --------------------------------------------------
# Chat Interface
# --------------------------------------------------

if st.session_state.rag_chain is not None:

    st.subheader("💬 Ask Questions About Your PDFs")

    # Restore current session history
    history = get_session_history(session_id)

    # Display previous messages
    for message in history.messages:

        if message.type == "human":
            role = "user"
        elif message.type == "ai":
            role = "assistant"
        else:
            continue

        with st.chat_message(role):
            st.markdown(message.content)

    # User input
    user_input = st.chat_input("Ask a question about your PDF...")

    if user_input:

        with st.chat_message("user"):
            st.markdown(user_input)

        with st.chat_message("assistant"):

            with st.spinner("Searching PDF and generating answer..."):

                try:

                    response = st.session_state.rag_chain.invoke(
                        {"input": user_input},
                        config={
                            "configurable": {
                                "session_id": session_id
                            }
                        }
                    )

                    answer = response["answer"]

                    st.markdown(answer)

                except Exception as e:

                    answer = f"Error: {e}"

                    st.error(answer)

else:

    if not api_key:
        st.warning("Please enter your Groq API key.")

    elif not uploaded_files:
        st.info("Please upload at least one PDF document.")
