import os
from dotenv import load_dotenv

# Document Loading
from langchain import embeddings
from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
# Text Splitting
from langchain_text_splitters import CharacterTextSplitter
# Updated Embedding and Vector Store imports
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings

load_dotenv()
def load_documents(directory_path='docs'):
    
    print(f"Loading documents from {directory_path}...")

    if not os.path.exists(directory_path):
        raise FileNotFoundError(f"Directory '{directory_path}' does not exist.")
    
    loader = DirectoryLoader(
        directory_path, glob='**/*.pdf',
        loader_cls=PyPDFLoader)
    documents = loader.load()
    
    if len(documents) == 0:
        raise ValueError(f"No PDF documents found in directory '{directory_path}'.")
    
    for i, doc in enumerate(documents):
        print(f"Document {i+1}: {doc.metadata['source']} (Length: {len(doc.page_content)} characters)")
        print(f"First 200 characters: {doc.page_content[:200]}...\n")
        print(f"Metadata: {doc.metadata}\n")
    return documents



 
def split_documents(documents,chunk_size=1000, chunk_overlap=0):
    print("Splitting documents into chunks...")
    text_splitter = CharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks = text_splitter.split_documents(documents)
     
    if  chunks:
        for i,chunk in enumerate(chunks[:5]):
            print(f'Chunk {i+1}')
            print(f"Source: {chunk.metadata['source']}")
            print(f"length: {len(chunk.page_content)} characters")
            
            print(f"Metadata: {chunk.page_content}\n")
            print("-" * 50)
    
        if len(chunks) > 5:
            print(f"...and {len(chunks) - 5} more chunks.")
        
        return chunks
   
def create_vector_store(chunks,presist_directory='db/chroma_db'):
    print("Creating vector store...")
    # embedding = from langchain_ollama import OllamaEmbeddings(model="nomic-embed-text")
    print("Generating embeddings for chunks...")
    embedding = OllamaEmbeddings(model="nomic-embed-text")
    vectorstore = Chroma.from_documents(
        documents=chunks, embedding=embedding,
        collection_name="pdf_docs",
        persist_directory=presist_directory,
        collection_metadata={"hnsw:space": "cosine"})
   
    return vectorstore

def main():
    print("functions")
    documents = load_documents()
    chunks = split_documents(documents)
    vectorstore = create_vector_store(chunks)
    print("Documents embedded and stored in Chroma vector store.")

if __name__ == "__main__":
    main()