import os
import tempfile
import streamlit as st

from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_google_genai import (
    ChatGoogleGenerativeAI,
    GoogleGenerativeAIEmbeddings
)

from langchain_chroma import Chroma

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import (
    RunnableParallel,
    RunnablePassthrough
)


# Load API Key
load_dotenv()

API_KEY = os.getenv("GOOGLE_API_KEY")


# Page Configuration
st.set_page_config(
    page_title="Smart PDF AI Assistant",
    page_icon="📚",
    layout="wide"
)


# Application Title
st.title("📚 Smart PDF AI Assistant")

st.write("Upload your PDF and ask questions about it.")


# Check API Key
if not API_KEY:
    st.error("Gemini API Key not found. Check your .env file.")
    st.stop()


# Initialize Models
@st.cache_resource
def load_models():

    llm = ChatGoogleGenerativeAI(
    model="gemini-3.8-flash",
    google_api_key=API_KEY,
    temperature=0,
    timeout=30
)
    

    embeddings = GoogleGenerativeAIEmbeddings(
        model="gemini-embedding-001",
        google_api_key=API_KEY
    )

    return llm, embeddings


# Custom Chain
def create_custom_chain(retriever, llm):

    prompt = ChatPromptTemplate.from_template("""
    You are a PDF Question Answering Assistant.

    Answer the question using ONLY the provided context.

    If the answer is not available in the context,
    say: This information is not available in the uploaded PDF.

    Context:
    {context}

    Question:
    {question}

    Answer:
    """)

    # Runnable Pipeline
    pipeline = (
        RunnableParallel(
            {
                "context": retriever,
                "question": RunnablePassthrough()
            }
        )
        | {
            "context": lambda x: "\n\n".join(
                doc.page_content for doc in x["context"]
            ),
            "question": lambda x: x["question"]
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    return pipeline


# Load Models
try:
    llm, embeddings = load_models()
    st.success("Gemini API Connected Successfully!")

except Exception as e:
    st.error(f"Model initialization error: {e}")
    st.stop()


# PDF Upload
uploaded_file = st.file_uploader(
    "Upload your PDF",
    type=["pdf"]
)


# Process PDF
if uploaded_file:

    if st.button("Process PDF"):

        try:
            with st.spinner("Reading and processing PDF..."):

                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=".pdf"
                ) as temp_file:

                    temp_file.write(uploaded_file.getvalue())
                    pdf_path = temp_file.name

                try:
                    loader = PyPDFLoader(pdf_path)
                    documents = loader.load()

                    if not documents:
                        st.error("No readable pages found.")
                        st.stop()

                    # Text Splitting
                    splitter = RecursiveCharacterTextSplitter(
                        chunk_size=1000,
                        chunk_overlap=200
                    )

                    chunks = splitter.split_documents(documents)

                    if not chunks:
                        st.error("No readable text found in PDF.")
                        st.stop()

                    # Vector Database
                    vector_store = Chroma.from_documents(
                        documents=chunks,
                        embedding=embeddings
                    )

                    # Retriever
                    retriever = vector_store.as_retriever(
                        search_kwargs={"k": 3}
                    )

                    # Create Custom Chain and Pipeline
                    chain = create_custom_chain(
                        retriever,
                        llm
                    )

                    st.session_state.retriever = retriever
                    st.session_state.chain = chain
                    st.session_state.pdf_name = uploaded_file.name
                    st.session_state.messages = []

                    st.success("PDF processed successfully!")

                    st.write("Total Pages:", len(documents))
                    st.write("Total Chunks:", len(chunks))

                finally:
                    if os.path.exists(pdf_path):
                        os.remove(pdf_path)

        except Exception as e:
            st.error(f"PDF Processing Error: {e}")


# Chat Interface
if "chain" in st.session_state:

    st.divider()

    st.subheader("💬 Chat with PDF")

    st.write("Document:", st.session_state.pdf_name)

    # Show Previous Messages
    for message in st.session_state.messages:

        with st.chat_message(message["role"]):
            st.write(message["content"])

    # User Question
    question = st.chat_input("Ask something about your PDF...")

    if question:

        st.session_state.messages.append(
            {
                "role": "user",
                "content": question
            }
        )

        with st.chat_message("user"):
            st.write(question)

        with st.chat_message("assistant"):

            try:
                with st.spinner("Finding the answer..."):

                    answer = st.session_state.chain.invoke(
                        question
                    )

                    st.write(answer)

                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": answer
                        }
                    )

            except Exception as e:
                st.error(f"Answer Generation Error: {e}")