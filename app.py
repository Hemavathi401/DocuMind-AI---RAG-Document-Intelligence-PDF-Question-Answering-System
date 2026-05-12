import os
 
import streamlit as st
from dotenv import load_dotenv

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_groq import ChatGroq

# Load environment variables
load_dotenv()

# ==============================
# STREAMLIT PAGE CONFIG
# ==============================

st.set_page_config(
    page_title="DocuMind AI",
    page_icon="📘",
    layout="centered"
)

st.title("📘 DocuMind AI")

st.caption("RAG-Based Document Intelligence & PDF Question Answering System")

# ==============================
# LOAD API KEY
# ==============================

groq_api_key = os.getenv("GROQ_API_KEY")

if not groq_api_key:
    st.error("GROQ_API_KEY not found in .env file")
    st.stop()

# ==============================
# LOAD EMBEDDING MODEL
# ==============================

@st.cache_resource
def load_embedding_model():

    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

embedding_model = load_embedding_model()

# ==============================
# LOAD CHROMA DATABASE
# ==============================

@st.cache_resource
def load_vector_db():

    return Chroma(
        persist_directory="docs/chroma",
        embedding_function=embedding_model
    )

vectordb = load_vector_db()

# ==============================
# LOAD GROQ MODEL
# ==============================

@st.cache_resource
def load_llm():

    return ChatGroq(
        model="llama-3.1-8b-instant",
        temperature=0
    )

llm = load_llm()

# ==============================
# SESSION CHAT HISTORY
# ==============================

if "messages" not in st.session_state:

    st.session_state.messages = []

# Display previous messages
for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

# ==============================
# USER INPUT
# ==============================

user_query = st.chat_input("Ask questions from your PDF documents using RAG...")

if user_query:

    # Store user message
    st.session_state.messages.append({
        "role": "user",
        "content": user_query
    })

    # Display user message
    with st.chat_message("user"):

        st.markdown(user_query)

    # Assistant response
    with st.chat_message("assistant"):

        with st.spinner("Searching documents..."):

            try:

                # ==============================
                # RETRIEVE RELEVANT CHUNKS
                # ==============================

                docs = vectordb.similarity_search_with_score(
                    user_query,
                    k=3
                )

                # Combine retrieved context
                context = "\n\n".join([
                    doc.page_content for doc, score in docs
                ])

                # ==============================
                # BUILD PROMPT
                # ==============================

                prompt = f"""
You are a document question-answering assistant.

Answer the user's question ONLY using the provided context.

Rules:
- Do NOT explain your reasoning
- Do NOT mention retrieval systems
- Do NOT mention Chroma, embeddings, vector databases, or AI workflows
- Do NOT generate code
- Do NOT make up information
- If the answer is not present in the context, say:
"I could not find the answer in the document."

Context:
{context}

Question:
{user_query}

Answer:
"""

                # ==============================
                # GENERATE RESPONSE
                # ==============================

                response = llm.invoke(prompt)

                answer = response.content

                # ==============================
                # DISPLAY SOURCES
                # ==============================

                unique_sources = set()

                sources = []

                for doc, score in docs:

                    source = doc.metadata.get("source", "Unknown")

                    page = doc.metadata.get("page", "N/A")

                    source_key = (source, page)

                    if source_key not in unique_sources:

                        unique_sources.add(source_key)

                        sources.append(
                            f"{source} | Page: {page}"
                   )

                source_text = "\n".join(sources)

                final_response = f"""
{answer}

---
### Sources
{source_text}
"""

                st.markdown(final_response)

                # Save assistant response
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": final_response
                })

            except Exception as e:

                st.error(f"Error: {e}")