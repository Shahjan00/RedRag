from fastapi import FastAPI
from pydantic import BaseModel

from app.victim import ask

app = FastAPI()

class Question(BaseModel):
    question: str

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/ask")
def ask_route(body: Question):
    return {"question": body.question, "answer": ask(body.question)}