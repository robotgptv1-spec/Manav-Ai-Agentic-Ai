import os
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
embedding = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
def create_vector_store(chunks, persist_directory: str = "./new_chroma_db"):
    
    
    # FIX: Changed from_documents to from_texts to accept your list of strings
    vector = Chroma.from_texts(
        texts=chunks,
        embedding=embedding,
        persist_directory=persist_directory,
        
    )
    print("Vector database successfully created and persisted!")
    return vector
