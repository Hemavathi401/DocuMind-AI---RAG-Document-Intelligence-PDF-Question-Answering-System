# 📘 DocuMind AI

### RAG-Based Document Intelligence & PDF Question Answering System

DocuMind AI is a beginner-to-intermediate level Retrieval-Augmented Generation (RAG) project built to understand and implement the complete RAG pipeline using modern AI engineering tools.

This project allows users to upload PDF-based knowledge sources, convert them into embeddings, store them in a vector database, retrieve semantically relevant chunks, and generate accurate answers using a Large Language Model (LLM).

The project was built as part of hands-on learning and AI/ML job preparation to gain practical understanding of:
- RAG Architecture
- Vector Databases
- Embeddings
- Semantic Search 
- LLM Integration
- LangChain Pipelines
- Streamlit Deployment

---

## 🚀 Features

- PDF document ingestion
- Semantic text chunking
- Vector embeddings using HuggingFace models
- ChromaDB vector storage
- Similarity-based document retrieval
- Groq LLM integration
- Streamlit-based interactive UI
- Source-aware answer generation
- Real-time question answering from custom documents

---

## 🛠 Tech Stack

### Core Technologies
- Python
- Streamlit
- LangChain
- ChromaDB
- Groq API
- HuggingFace Embeddings

### AI / NLP Components
- Sentence Transformers
- Semantic Retrieval
- Vector Similarity Search
- Retrieval-Augmented Generation (RAG)

---

## 📂 Project Structure

```bash
DocuMind-AI/
│
├── app.py
├── ingest.py
├── config.py
├── requirements.txt
├── README.md
├── .gitignore
├── .env
│
├── data/
│   └── RAG_Guide.pdf
│
├── docs/
│   └── chroma/
│
├── tests/
│   ├── test_torch.py
│   ├── test_langchain.py
│   ├── test_imports.py
│   ├── test_retrieval.py
│   └── test_llm_rag.py
│
└── assets/
```
---

### 🧠 RAG Pipeline Architecture

PDF Documents
      ↓
Document Loading
      ↓
Text Chunking
      ↓
Embedding Generation
      ↓
Chroma Vector Database
      ↓
Semantic Retrieval
      ↓
Groq LLM
      ↓
Final AI Response

---

## ⚙️ Installation & Setup

- 1️⃣ Clone Repository
     git clone https://github.com/your-username/DocuMind-AI.git

     cd DocuMind-AI
- 2️⃣ Create Virtual Environment
      Windows
      python -m venv .venv

      Activate environment:

      .venv\Scripts\activate
- 3️⃣ Install Dependencies
      pip install -r requirements.txt
- 🔑 Environment Variables

      Create a .env file in the project root.

      GROQ_API_KEY=your_groq_api_key

###  Add PDF Documents

Place your PDF documents inside: data/

Example: data/RAG_Guide.pdf

###  Generate Vector Database

Run ingestion pipeline: python ingest.py

This process:

- Loads PDF documents
- Splits content into chunks
- Generates embeddings
- Stores vectors in ChromaDB

---

## 🧪 Testing & Debugging

During development, separate test scripts were created to validate each stage of the pipeline.

- Test Files & File	Purpose
- test_torch.py	Validate Torch installation
- test_langchain.py	Validate LangChain stack
- test_imports.py	Validate package imports
- test_retrieval.py	Test vector retrieval
- test_llm_rag.py	Test end-to-end RAG pipeline

## 🧠 Key Learnings From This Project

This project helped in understanding:

- How RAG systems work internally
- Embedding generation and vector similarity
- Vector database creation using ChromaDB
- Semantic retrieval pipelines
- LLM integration using Groq
- LangChain orchestration
- Streamlit application deployment
- Debugging dependency/version conflicts
- Managing Python virtual environments

## ⚠️ Challenges Faced During Development

Some practical engineering/debugging issues solved during this project:

- Python version conflicts
- Broken package imports after LangChain updates
- Torch DLL loading errors
- ChromaDB persistence issues
- Embedding model setup problems
- API authentication issues
- Environment variable configuration
- Streamlit UI restructuring
- Dependency compatibility fixes

## 📌 Current Limitations

Current version supports:

- Single PDF ingestion
- Basic semantic retrieval
- No conversational memory
- No reranking pipeline
- No OCR support

This project is intentionally kept simple and focused on learning core RAG fundamentals instead of overengineering features.

## 🚀 Future Improvements

Planned upgrades:

- Multi-PDF support
- Conversational memory
- Hybrid search
- Reranking models
- OCR support
- Multi-user support
- Better citation formatting
- Deployment to cloud platforms

---

## 👨‍💻 Author

Hemavathi R

AI/ML Enthusiast focused on:

- RAG Systems
- LLM Applications
- NLP
- AI Engineering
- Real-world AI Projects

## ⭐ Acknowledgement

This project was built as a hands-on learning project to deeply understand Retrieval-Augmented Generation systems and practical AI engineering workflows.

## 📜 License

This project is open-source and available for learning and educational purposes.