"""Tests for LoopSE REST API endpoints"""
import pytest
from fastapi.testclient import TestClient

from loopse.api import app


@pytest.fixture
def client():
    return TestClient(app)


def test_health_check(client):
    resp = client.get("/api/v1/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["version"] == "5.0.0"


def test_list_runs_empty(client):
    resp = client.get("/api/v1/runs")
    assert resp.status_code == 200
    assert resp.json() == []


def test_get_run_not_found(client):
    resp = client.get("/api/v1/runs/nonexistent-id")
    assert resp.status_code == 404


def test_run_sync_missing_cool(client):
    resp = client.post("/api/v1/run", json={
        "cool_path": "/nonexistent/path.cool",
        "chrom": "chr21",
    })
    assert resp.status_code == 500


def test_async_submit_and_query(client):
    resp = client.post("/api/v1/run/async", json={
        "cool_path": "/nonexistent/path.cool",
        "chrom": "chr21",
    })
    assert resp.status_code == 200
    data = resp.json()
    assert "run_id" in data
    assert data["status"] == "submitted"


def test_artifact_download_not_found(client):
    resp = client.get("/api/v1/runs/nonexistent/artifacts/loops_csv")
    assert resp.status_code == 404


def test_openapi_schema_available(client):
    resp = client.get("/openapi.json")
    assert resp.status_code == 200
    schema = resp.json()
    assert "/api/v1/health" in schema["paths"]
    assert "/api/v1/run" in schema["paths"]
