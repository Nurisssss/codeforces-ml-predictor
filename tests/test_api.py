import pytest
from fastapi.testclient import TestClient

from app.main import MAX_BATCH, app


@pytest.fixture
def client(small_bundle_path, monkeypatch):
    monkeypatch.setenv("MODEL_PATH", str(small_bundle_path))
    with TestClient(app) as c:
        yield c


@pytest.fixture
def client_without_model(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "missing.joblib"))
    with TestClient(app) as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["model_loaded"] is True


def test_model_info_hides_estimators(client):
    info = client.get("/model").json()
    assert {"statement", "letter", "letter+division"} <= set(info["models"])
    assert "estimator" not in info["models"]["letter"]


def test_predict(client, sample_statement):
    r = client.post("/predict", json={"statement": sample_statement})
    assert r.status_code == 200
    body = r.json()
    assert body["used_letter"] is True and body["rating"] % 100 == 0
    assert "x-process-time-ms" in r.headers


def test_predict_with_explicit_index(client, sample_statement):
    r = client.post("/predict", json={"statement": sample_statement, "index": "E2"})
    assert r.status_code == 200


@pytest.mark.parametrize("payload", [
    {"statement": "too short"},
    {"statement": "x" * 60, "index": "AB"},
    {"statement": "x" * 50_001},
    {},
])
def test_invalid_input_is_rejected(client, payload):
    assert client.post("/predict", json=payload).status_code == 422


def test_batch(client, sample_statement):
    items = [{"statement": sample_statement}, {"statement": sample_statement, "index": "A"}]
    r = client.post("/predict/batch", json={"items": items})
    assert r.status_code == 200 and len(r.json()["predictions"]) == 2


def test_batch_limit(client, sample_statement):
    items = [{"statement": sample_statement}] * (MAX_BATCH + 1)
    assert client.post("/predict/batch", json={"items": items}).status_code == 422


def test_without_model_returns_503(client_without_model, sample_statement):
    assert client_without_model.get("/health").json()["model_loaded"] is False
    r = client_without_model.post("/predict", json={"statement": sample_statement})
    assert r.status_code == 503


def test_index_page_is_served(client):
    r = client.get("/")
    assert r.status_code == 200 and "How hard is" in r.text
    assert client.get("/static/app.js").status_code == 200


def test_predict_form(client, form_payload):
    r = client.post("/predict/form", json=form_payload)
    assert r.status_code == 200
    body = r.json()
    assert body["low"] <= body["rating"] <= body["high"]
    assert body["coverage"] == 0.85
    assert body["signals"]["letter_position"] == 3


def test_predict_form_without_letter(client, form_payload):
    form_payload["index"] = None
    body = client.post("/predict/form", json=form_payload).json()
    assert body["used_letter"] is False and body["signals"]["letter_position"] is None


@pytest.mark.parametrize("change", [
    {"time_limit_s": 0}, {"time_limit_s": 100}, {"memory_mb": 4},
    {"legend": "too short"}, {"index": "?"}, {"output_spec": ""},
])
def test_predict_form_validation(client, form_payload, change):
    form_payload.update(change)
    assert client.post("/predict/form", json=form_payload).status_code == 422


def test_predict_with_division(client, sample_statement):
    body = client.post("/predict", json={"statement": sample_statement, "division": "div2"}).json()
    assert body["used_division"] is True and body["model"] == "letter+division: metadata"


def test_unknown_division_is_rejected(client, sample_statement):
    r = client.post("/predict", json={"statement": sample_statement, "division": "div9"})
    assert r.status_code == 422


def test_form_with_division(client, form_payload):
    form_payload["division"] = "div1"
    body = client.post("/predict/form", json=form_payload).json()
    assert body["used_division"] is True and body["used_letter"] is True


def test_tags_endpoint_lists_codeforces_tags(client):
    tags = client.get("/tags").json()
    assert "dp" in tags and "data structures" in tags and "*special" not in tags


def test_form_with_tags_and_no_letter_uses_the_tags_model(client, form_payload):
    form_payload.update(index=None, tags=["dp", "greedy"])
    body = client.post("/predict/form", json=form_payload).json()
    assert body["used_tags"] is True and body["used_letter"] is False
    assert body["model"].startswith("tags") and body["signals"]["n_tags"] == 2


def test_predict_accepts_tags(client, sample_statement):
    r = client.post("/predict", json={"statement": sample_statement, "tags": ["math"]})
    assert r.status_code == 200


@pytest.mark.parametrize("tags", [["not a tag"], ["*special"], ["dp"] * 11])
def test_bad_tags_are_rejected(client, form_payload, tags):
    form_payload["tags"] = tags
    assert client.post("/predict/form", json=form_payload).status_code == 422
