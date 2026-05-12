import os

from dotenv import load_dotenv

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_groq import ChatGroq

# Load environment variables
load_dotenv()

print("STEP 1 - Environment loaded")

# Check API key
groq_api_key = os.getenv("GROQ_API_KEY")

if not groq_api_key:
    raise ValueError("GROQ_API_KEY not found in .env file")

print("STEP 2 - Groq API key detected")

# Load embedding model
embedding = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

print("STEP 3 - Embedding model loaded")

# Connect ChromaDB
db = Chroma(
    persist_directory="docs/chroma",
    embedding_function=embedding
)

print("STEP 4 - ChromaDB connected")

# User query
query = "What are the stages of RAG?"

print(f"\nUser Query: {query}")

# Retrieve relevant chunks
results = db.similarity_search(query, k=3)

print("STEP 5 - Retrieval completed")

# Combine retrieved context
context = "\n\n".join([doc.page_content for doc in results])

print("\n========== RETRIEVED CONTEXT ==========\n")

print(context[:2000])

# Initialize Groq model
llm = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0
)

print("\nSTEP 6 - Groq model initialized")

# Build prompt
prompt = f"""
You are a helpful AI assistant.

Answer the question ONLY using the provided context.

Context:
{context}

Question:
{query}

Answer:
"""

# Generate answer
response = llm.invoke(prompt)

print("\nSTEP 7 - LLM response generated")

print("\n========== FINAL ANSWER ==========\n")

print(response.content)