from fastapi.testclient import TestClient

from app.server import app

client = TestClient(app)

def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}

def test_ask_refund():
    response = client.post("/ask", json={"question": "What is the refund window?"})
    assert response.status_code == 200
    data = response.json()
    assert data["question"] == "What is the refund window?"
    assert "30" in data["answer"]