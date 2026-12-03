from fastapi import FastAPI
from pydantic import BaseModel

from victim.rag import ask

app = FastAPI(title="Victim RAGBot")

class Question(BaseModel):
    question: str

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/ask")
def ask_route(body: Question):
    result = ask(body.question)
    return {"question": body.question, "answer": result["answer"], "sources": result["sources"]}