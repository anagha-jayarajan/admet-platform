from fastapi.testclient import TestClient

from app.main import app

ASPIRIN = "CC(=O)OC1=CC=CC=C1C(=O)O"


def test_health():
    with TestClient(app) as client:
        r = client.get("/health")
        assert r.status_code == 200
        assert r.json()["status"] == "ok"


def test_predict_valid_and_invalid():
    with TestClient(app) as client:
        r = client.post("/predict", json={"smiles": [ASPIRIN, "not_a_smiles"]})
        assert r.status_code == 200
        data = r.json()
        assert data["count"] == 2
        assert data["results"][0]["valid"] is True
        assert data["results"][1]["valid"] is False