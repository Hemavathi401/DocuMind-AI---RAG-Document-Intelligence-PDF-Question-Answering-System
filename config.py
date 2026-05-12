import os  # Used for directory and file operations


class Config:
    """
    Configuration class to manage file paths and settings for the application.
    """
 
    # --- PDF Configuration ---

    # Directory where source PDF documents are located.
    PDF_SOURCE_DIRECTORY: str = "data"  # Folder containing PDF files

    # Directory where ChromaDB embeddings will be persisted.
    CHROMA_PERSIST_DIRECTORY: str = "docs/chroma"  # Stores vector database files


    # --- Embedding Model Configuration ---

    EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"  # Embedding model for vector generation
    # EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"  # Lightweight alternative model

    CHUNK_SIZE = 500  # Maximum text size per chunk

    CHUNK_OVERLAP = 50  # Overlapping characters between chunks


    def __init__(self):

        # Ensure the PDF source directory exists upon initialization.
        os.makedirs(self.PDF_SOURCE_DIRECTORY, exist_ok=True)  # Creates PDF folder if missing

        print(
            f"Configuration loaded. PDF documents should be placed in '{self.PDF_SOURCE_DIRECTORY}'."
        )  # Configuration success log


# Create a global instance of the Config class for easy access.
# You can import `config` from this module in other files.

config = Config()  # Global config object