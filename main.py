# main.py
from fastapi import FastAPI
from app.routes import documents
from app.routes import query

app = FastAPI(title="RAG-Pinecone Backend")

app.include_router(documents.router)
app.include_router(query.router)

@app.get("/")
def health_check():
    return {"status": "ok"}
