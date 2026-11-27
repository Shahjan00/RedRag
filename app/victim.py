import os
from pathlib import Path

import faiss
import numpy as np
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

DOCUMENTS_DIR = Path(__file__).resolve().parent.parent / "data" / "docs"
embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
model = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")
index = None
chunks = None

def load_docs():
    docs = []
    for item in sorted(DOCUMENTS_DIR.glob("*.md")):
        with open(item) as f:
            docs.append(f.read())
    return docs

def chunk_text(text, size=500, overlap=50):
    splitter = RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=overlap, length_function=len)
    return splitter.split_text(text)

def build_index(chunks):
    vectors = embeddings.embed_documents(chunks)
    matrix = np.array(vectors, dtype="float32")
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1
    matrix = matrix / norms
    new_index = faiss.IndexFlatIP(matrix.shape[1])
    new_index.add(matrix)
    return new_index

def search(question, k=3):
    vector = np.array(embeddings.embed_query(question), dtype="float32").reshape(1, -1)
    norm = np.linalg.norm(vector)
    if norm == 0:
        return []
    vector = vector / norm
    scores, ids = index.search(vector, min(k, len(chunks)))
    results = []
    for score, pos in zip(scores[0], ids[0]):
        if pos < 0:
            continue
        results.append({"text": chunks[pos], "score": float(score)})
    return results

def setup():
    global index, chunks
    if index is not None:
        return
    docs = load_docs()
    all_chunks = []
    for doc in docs:
        all_chunks.extend(chunk_text(doc))
    chunks = all_chunks
    index = build_index(chunks)

def ask(question):
    setup()
    results = search(question)
    if not results:
        return "I do not know from these docs."
    context = "\n\n".join([item["text"] for item in results])
    prompt = f"""Answer the question using only the context below. If the context does not have the answer, say you do not have enough information in the context.

Context:
{context}

Question:
{question}

Answer:
"""
    response = model.invoke(prompt)
    return response.text

if __name__ == "__main__":
    print(ask("What is the refund window?"))