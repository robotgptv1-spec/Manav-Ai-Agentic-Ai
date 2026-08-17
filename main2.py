import requests
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from fastapi import UploadFile, File
import os
from load_file import load_pdf
from text_chunk import chunk_text
from vector import create_vector_store
import shutil
from rag_llm import refine_rag_answer
from agent import run_agent   # <-- naya import: agentic loop

UPLOAD_DIR = "./uploaded_files"
os.makedirs(UPLOAD_DIR, exist_ok=True)
app = FastAPI(title="Manav Agentic AI")

# Setup Jinja2 templates directory
templates = Jinja2Templates(directory="templates")

DB_DIR = "./new_chroma_db"

# Initialize Vector DB on startup
db = None


@app.post("/api/upload-pdf")
async def upload_pdf(file: UploadFile = File(...)):
    if not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are allowed.")

    file_path = os.path.join(UPLOAD_DIR, file.filename)

    try:
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        global db
        pdf_file = load_pdf(file_path)
        chunks = chunk_text(pdf_file)
        db = create_vector_store(chunks, DB_DIR)

        return {"message": f"Successfully uploaded and indexed {file.filename}", "chunks": len(chunks)}

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to process file: {str(e)}")


class QueryRequest(BaseModel):
    query: str


@app.get("/", response_class=HTMLResponse)
async def read_root(request: Request):
    """Serves the main HTML interface."""
    return templates.TemplateResponse("index.html", {"request": request})


@app.post("/api/ask")
async def ask_question(request: QueryRequest):
    """
    Ab ye direct vector-search + LLM nahi karta.
    Iske bajaye 'run_agent' ko call karta hai jo khud decide karta hai
    ki RAG search chahiye, web search chahiye, calculator chahiye,
    ya sirf seedha jawab de sakta hai.
    """
    try:
        result = run_agent(request.query, db=db)
       
        return {
            "answer": refine_rag_answer(request.query, result["answer"]),
            "tool_trace": result["tool_trace"],   # frontend pe dikha sakte ho "Agent used: web_search"
            "iterations": result["iterations"]
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    
@app.post("/api/delete-pdf")
async def delete_pdf():
    """
    Deletes the uploaded PDF and the associated vector database.
    """
    try:
        # Delete all files in the UPLOAD_DIR
        for filename in os.listdir(UPLOAD_DIR):
            file_path = os.path.join(UPLOAD_DIR, filename)
            if os.path.isfile(file_path):
                os.remove(file_path)

        # Delete the vector database directory
        if os.path.exists(DB_DIR):
            shutil.rmtree(DB_DIR)

        global db
        db = None  # Reset the in-memory database

        return {"message": "Successfully deleted uploaded PDF and vector database."}

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to delete files: {str(e)}")