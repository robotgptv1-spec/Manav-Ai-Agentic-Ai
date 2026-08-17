import requests 
import json
ollama_url = "http://localhost:11434/chat"  # Replace with your Ollama server URL
ollama_model = "llama3.2:3b"

def refine_rag_answer(query, rag_answer):
    """
    Refine the RAG answer using the Ollama model.
    
    Parameters:
    - query: The original user query.
    - rag_answer: The answer obtained from the RAG search.
    
    Returns:
    - A refined answer from the Ollama model.
    """
    prompt = f"User Query: {query}\nRAG Answer: {rag_answer}\nRefine the RAG answer to be more accurate and relevant."
    
    payload = {
        "model": ollama_model,
        "prompt": prompt,
        "max_tokens": 200
    }
    
    try:
        response = requests.post(ollama_url, json=payload)
        response.raise_for_status()
        refined_answer = response.json().get("text", "")
        return refined_answer
    except requests.exceptions.RequestException as e:
        print(f"Error refining RAG answer: {e}")
        return rag_answer  # Return the original RAG answer if refinement fails