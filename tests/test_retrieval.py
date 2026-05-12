print("STEP 1 - Imports starting")

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

print("STEP 2 - Imports completed")

embedding = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

print("STEP 3 - Embedding model loaded")

db = Chroma(
    persist_directory="docs/chroma",
    embedding_function=embedding
)

print("STEP 4 - Chroma DB connected")

query = "What are the stages of RAG?"

results = db.similarity_search_with_score(query, k=3)

print("STEP 5 - Retrieval completed")

for i, (doc, score) in enumerate(results):

    print(f"\n========== RESULT {i+1} ==========")

    print(f"\nSimilarity Score: {score}")

    print(f"\nContent:\n{doc.page_content[:500]}")