from fastapi import FastAPI, HTTPException
from rag_system import RAGSystem
from pydantic import BaseModel
from typing import List

app = FastAPI(title="RAG API With Gemini", version="1.0.0")
rag_system = RAGSystem()

class DocumentRequest(BaseModel):
    documents: List[str]
    collection_name: str = 'Knowledge_base'

class QueryRequest(BaseModel):
    query:str


@app.post("/add-documents")
async def add_documents(request: DocumentRequest):
    """Add documents to the knowledge base"""
    try:
        rag_system.add_documents(request.documents, request.collection_name)
        return {"message": f"Successfully added {len(request.documents)} documents"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/query")
async def query_knowledge_base(request: QueryRequest):
    """Query the knowledge base"""
    try:
        answer = rag_system.generate_answer(request.query)
        return {"query": request.query, "answer": answer}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
async def health_check():
    return {"status": "healthy"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000) 


