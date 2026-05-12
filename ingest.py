import os  # Used for file and directory operations

from langchain_community.document_loaders import PyPDFLoader  # Loads PDF documents
from langchain_text_splitters import RecursiveCharacterTextSplitter  # Splits text into chunks
from langchain_huggingface import HuggingFaceEmbeddings  # Generates embeddings
from langchain_chroma import Chroma  # Vector database for embeddings

from config import config  # Imports project configuration


def load_pdf_content(pdf_directory: str): 
    """
    Loads PDF documents from a specified directory.

    Args:
        pdf_directory (str): Folder containing PDF files.

    Returns:
        list: List of loaded PDF pages.
    """

    print(f"\nStarting PDF document loading from '{pdf_directory}'...")  # Start loading log

    # Check if PDF directory exists
    if not os.path.exists(pdf_directory):

        print(f"Error: PDF directory '{pdf_directory}' not found.")  # Missing folder log

        return []  # Return empty list if folder missing

    all_pdf_docs = []  # Stores all PDF pages

    # Iterate through all files inside folder
    for filename in os.listdir(pdf_directory):

        # Process only PDF files
        if filename.endswith(".pdf"):

            filepath = os.path.join(pdf_directory, filename)  # Create full file path

            print(f"Loading PDF: {filepath}")  # Current file log

            try:
                loader = PyPDFLoader(filepath)  # Initialize PDF loader

                pages = loader.load()  # Load PDF pages

                all_pdf_docs.extend(pages)  # Add pages into main list

                print(f"Loaded {len(pages)} pages from '{filename}'")  # Success log

            except Exception as e:

                print(f"Error loading '{filepath}': {e}")  # Error log

    # Check if no PDFs loaded
    if not all_pdf_docs:

        print("No PDF documents were loaded.")  # Empty load log

    else:

        print(f"\nTotal PDF pages loaded: {len(all_pdf_docs)}")  # Total pages log

    return all_pdf_docs  # Return loaded PDF pages


def split_documents(documents):
    """
    Splits documents into smaller chunks.

    Args:
        documents (list): Loaded documents.

    Returns:
        list: Chunked documents.
    """

    print("\nStarting document chunking...")  # Chunking start log

    chunk_size = config.CHUNK_SIZE  # Chunk size from config

    chunk_overlap = config.CHUNK_OVERLAP  # Overlap size from config

    print(f"Chunk Size: {chunk_size}")  # Chunk size log

    print(f"Chunk Overlap: {chunk_overlap}")  # Overlap log

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,  # Maximum chunk size
        chunk_overlap=chunk_overlap  # Overlap between chunks
    )

    chunked_docs = splitter.split_documents(documents)  # Split documents

    print(f"Created {len(chunked_docs)} chunks.")  # Chunk count log

    return chunked_docs  # Return chunked documents


def create_embeddings():
    """
    Initializes HuggingFace embedding model.

    Returns:
        HuggingFaceEmbeddings: Embedding model instance.
    """

    model_name = config.EMBEDDING_MODEL_NAME  # Embedding model name

    print(f"\nLoading embedding model: {model_name}")  # Model loading log

    embeddings = HuggingFaceEmbeddings(
        model_name=model_name  # Embedding model
    )

    print("Embedding model loaded successfully.")  # Success log

    return embeddings  # Return embedding model


def create_vector_database(chunked_docs, embeddings, persist_directory):
    """
    Creates and stores Chroma vector database.

    Args:
        chunked_docs (list): Document chunks.
        embeddings: Embedding model.
        persist_directory (str): Storage folder.
    """

    print(f"\nCreating Chroma vector database at '{persist_directory}'...")  # DB creation log

    # Create directory if missing
    os.makedirs(persist_directory, exist_ok=True)

    vectordb = Chroma.from_documents(
        documents=chunked_docs,  # Input chunks
        embedding=embeddings,  # Embedding model
        persist_directory=persist_directory  # Storage path
    )

    print("Chroma vector database created successfully.")  # Success log

    return vectordb  # Return vector database


def ingest_all_documents():
    """
    Complete ingestion pipeline:
    PDF -> Chunking -> Embeddings -> ChromaDB
    """

    print("\n========== STARTING DOCUMENT INGESTION ==========")

    # Step 1: Load PDFs
    pdf_docs = load_pdf_content(config.PDF_SOURCE_DIRECTORY)

    # Stop if no documents loaded
    if not pdf_docs:

        print("No PDF documents found. Exiting ingestion.")  # Exit log

        return

    # Step 2: Split documents
    chunked_docs = split_documents(pdf_docs)

    # Step 3: Load embeddings
    embeddings = create_embeddings()

    # Step 4: Create vector database
    create_vector_database(
        chunked_docs=chunked_docs,
        embeddings=embeddings,
        persist_directory=config.CHROMA_PERSIST_DIRECTORY
    )

    print("\n========== DOCUMENT INGESTION COMPLETED ==========")

    print(f"Vector DB saved at: {config.CHROMA_PERSIST_DIRECTORY}")


# Runs only when file executed directly
if __name__ == "__main__":

    ingest_all_documents()