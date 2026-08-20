import os
import streamlit as st
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import (
    GoogleGenerativeAIEmbeddings,
    ChatGoogleGenerativeAI
)

from langchain_community.vectorstores import Chroma

# ==========================================
# PAGE CONFIG
# ==========================================

st.set_page_config(
    page_title="Resume Assistant RAG",
    page_icon="📄",
    layout="wide"
)

st.title("📄 Resume Assistant RAG")
st.write("Upload your resume and ask questions about it.")

# ==========================================
# LOAD ENV
# ==========================================

load_dotenv()

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

# ==========================================
# FILE UPLOAD
# ==========================================

uploaded_file = st.file_uploader(
    "Upload Resume",
    type=["pdf"]
)

# ==========================================
# PROCESS RESUME
# ==========================================

if uploaded_file is not None:

    st.success(f"Uploaded: {uploaded_file.name}")

    if st.button("Process Resume"):

        with st.spinner("Processing Resume..."):

            # Create folder if not exists
            os.makedirs("data/resumes", exist_ok=True)

            # Save uploaded file
            file_path = os.path.join(
                "data/resumes",
                uploaded_file.name
            )

            with open(file_path, "wb") as f:
                f.write(uploaded_file.getbuffer())

            # ==================================
            # LOAD PDF
            # ==================================

            loader = PyPDFLoader(file_path)

            documents = loader.load()

            # ==================================
            # CHUNKING
            # ==================================

            splitter = RecursiveCharacterTextSplitter(
                chunk_size=800,
                chunk_overlap=100
            )

            chunks = splitter.split_documents(documents)

            # ==================================
            # EMBEDDINGS
            # ==================================

            embeddings = GoogleGenerativeAIEmbeddings(
                model="models/gemini-embedding-2",
                google_api_key=GOOGLE_API_KEY
            )

            # ==================================
            # VECTOR STORE
            # ==================================

            vector_store = Chroma.from_documents(
                documents=chunks,
                embedding=embeddings,
                persist_directory="chroma_db"
            )

            # Store in session
            st.session_state.vector_store = vector_store

            st.success("✅ Resume Processed Successfully!")

# ==========================================
# QUESTION SECTION
# ==========================================

st.divider()

st.header("Ask Questions About Resume")

question = st.text_input(
    "Enter your question:",
    placeholder="What skills does Deep have?"
)

# ==========================================
# ANSWER QUESTION
# ==========================================

if st.button("Get Answer"):

    if question.strip() == "":
        st.warning("Please enter a question.")

    elif "vector_store" not in st.session_state:
        st.error("Please upload and process a resume first.")

    else:

        with st.spinner("Thinking..."):

            # ==================================
            # RETRIEVER
            # ==================================

            retriever = st.session_state.vector_store.as_retriever(
                search_kwargs={"k": 3}
            )

            docs = retriever.invoke(question)

            # ==================================
            # CONTEXT
            # ==================================

            context = "\n\n".join(
                [doc.page_content for doc in docs]
            )

            # ==================================
            # PROMPT
            # ==================================

            prompt = f"""
            You are a Resume Assistant.

            Answer ONLY using the resume information provided.

            If the information is not present in the resume,
            say:

            "I could not find that information in the resume."

            Resume Context:
            {context}

            Question:
            {question}

            Answer:
            """

            # ==================================
            # GEMINI
            # ==================================

            llm = ChatGoogleGenerativeAI(
                model="gemini-3.6-flash",
                google_api_key=GOOGLE_API_KEY
            )

            response = llm.invoke(prompt)

            # ==================================
            # OUTPUT
            # ==================================

            st.subheader("Answer")
            
            if isinstance(response.content, list):
                
                answer = ""
                
                for item in response.content:
                    
                    if isinstance(item, dict):
                        answer += item.get("text", "")
                        
                    else:
                        answer += str(item)
                st.success(answer)
            
            else:
                st.success(response.content)
                    

            # ==================================
            # DEBUG SECTION
            # ==================================

            with st.expander("Retrieved Chunks"):

                for i, doc in enumerate(docs, start=1):

                    st.markdown(f"### Chunk {i}")

                    st.write(doc.page_content)

                    st.divider()