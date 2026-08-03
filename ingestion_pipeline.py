import os
from langchain_community.document_loaders import TextLoader, DirectoryLoader, PyPDFLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from dotenv import load_dotenv

load_dotenv()

def load_documents(docs_path = "docs"):
    print(f"Loading documents from {docs_path}...")

    if not os.path.exists(docs_path):
        raise FileNotFoundError(f"Directory {docs_path} does not exist.")
    
    loader = DirectoryLoader(docs_path, glob="**/*.pdf", loader_cls= PyPDFLoader,   show_progress=True)
    documents = loader.load()

    print(f"Loaded {len(documents)} documents.")

    if len(documents) == 0:
        raise FileNotFoundError(f"No .pdf files found in {docs_path}. Please add your company documents.")

        '''
    for i, doc in enumerate(documents[:2]):  # Show first 2 documents
        print(f"\nDocument {i+1}:")
        print(f"  Source: {doc.metadata['source']}")
        print(f"  Content length: {len(doc.page_content)} characters")
        print(f"  Content preview: {doc.page_content[:100]}...")
        print(f"  metadata: {doc.metadata}")
        '''
    return documents

def split_documents(documents, chunk_size=1200, chunk_overlap=250):
    print(f"Splitting documents into chunks of size {chunk_size} with overlap {chunk_overlap}...")

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1200,
        chunk_overlap=250,
        separators=[
            "\n\n",   # Paragraphs
            "\n",     # Lines
            ". ",     # Sentences
            " ",      # Words
            ""        # Individual characters as last resort
            ]
        )
    chunks = text_splitter.split_documents(documents)

    if chunks:
         for i, chunk in enumerate(chunks[:5]):
            print(f"\n--- Chunk {i+1} ---")
            print(f"Source: {chunk.metadata['source']}")
            print(f"Length: {len(chunk.page_content)} characters")
            print(f"Content:")
            print(chunk.page_content)
            print("-" * 50)
        
         if len(chunks) > 5:
            print(f"\n... and {len(chunks) - 5} more chunks")


    print(f"Created {len(chunks)} chunks.")
    return chunks


def create_vector_store(chunks, persist_directory="db/chroma_database"):
    """Create and persist ChromaDB vector store"""
    print("Creating embeddings and storing in ChromaDB...")
        
    embedding_model = OpenAIEmbeddings(model="text-embedding-3-small")
    
    # Create ChromaDB vector store
    print("--- Creating vector store ---")
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        persist_directory=persist_directory, 
        collection_metadata={"hnsw:space": "cosine"}
    )
    print("--- Finished creating vector store ---")
    
    print(f"Vector store created and saved to {persist_directory}")
    return vectorstore



def main():

    persistant_directory = "db/chroma_database"
    print("Starting ingestion pipeline...")

    #1 load documents
    documents = load_documents(docs_path = "docs") 
    #2 Split documents into chunks
    chunks = split_documents(documents, chunk_size=1200, chunk_overlap=250)
    #3 Create embeddings and store in vector database
    vectorstore = create_vector_store(chunks, persistant_directory)   

if __name__ == "__main__":
    main()