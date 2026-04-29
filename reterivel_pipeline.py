from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from dotenv import load_dotenv

load_dotenv()

persist_directory = 'db/chroma_db'

embedding = OllamaEmbeddings(model="nomic-embed-text")

db = Chroma(
    collection_name="pdf_docs", 
    embedding_function=embedding,
    persist_directory=persist_directory,
    collection_metadata={"hnsw:space": "cosine"})

query = "What is the law of repression?"
retriever = db.as_retriever(search_kwargs={"k": 3})

results = retriever.invoke(query)

print(f"user query: {query}")
for i, result in enumerate(results):
    print(f'Document {i}:\n {result.page_content}\n')