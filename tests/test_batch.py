"""Tests for BatchService and batch API endpoints"""
import tempfile
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from loopse.api import app
from loopse.schema.pipeline_schema import PipelineExecutionRequest
from loopse.service.batch_service import BatchService


@pytest.fixture
def client():
    return TestClient(app)


# ---------- BatchService unit ----------

def test_batch_service_submit_and_query():
    with tempfile.TemporaryDirectory() as tmp:
        service = BatchService(tmp, max_workers=1)
        base = PipelineExecutionRequest(cool_path="/nonexistent.cool")
        batch_id = service.submit_chrom_batch(base, chromosomes=["chr1", "chr2"])
        # Wait for async batch to finish
        for _ in range(30):
            batch = service.get_batch(batch_id)
            if batch.status in ("completed", "partial", "cancelled"):
                break
            time.sleep(0.3)
        assert batch is not None
        assert batch.total == 2
        assert batch.failed == 2  # cool file doesn't exist


def test_batch_service_list():
    with tempfile.TemporaryDirectory() as tmp:
        service = BatchService(tmp, max_workers=1)
        base = PipelineExecutionRequest(cool_path="/nonexistent.cool")
        service.submit_chrom_batch(base, chromosomes=["chr1"])
        batches = service.list_batches()
        assert len(batches) == 1


def test_batch_service_nonexistent():
    with tempfile.TemporaryDirectory() as tmp:
        service = BatchService(tmp, max_workers=1)
        assert service.get_batch("no-such-id") is None


# ---------- Batch API ----------

def test_batch_chrom_api(client):
    resp = client.post("/api/v1/batch/chrom", json={
        "base_request": {"cool_path": "/nonexistent.cool"},
        "chromosomes": ["chr1", "chr2"],
    })
    assert resp.status_code == 200
    data = resp.json()
    assert "batch_id" in data
    assert data["chromosomes"] == ["chr1", "chr2"]


def test_batch_samples_api(client):
    resp = client.post("/api/v1/batch/samples", json={
        "requests": [
            {"cool_path": "/a.cool", "chrom": "chr1"},
            {"cool_path": "/b.cool", "chrom": "chr2"},
        ]
    })
    assert resp.status_code == 200
    data = resp.json()
    assert data["sample_count"] == 2


def test_list_batches_api(client):
    resp = client.get("/api/v1/batches")
    assert resp.status_code == 200


def test_get_batch_not_found(client):
    resp = client.get("/api/v1/batches/nonexistent")
    assert resp.status_code == 404


def test_batch_service_cancel():
    with tempfile.TemporaryDirectory() as tmp:
        service = BatchService(tmp, max_workers=1)
        base = PipelineExecutionRequest(cool_path="/nonexistent.cool")
        batch_id = service.submit_chrom_batch(base, chromosomes=["chr1", "chr2", "chr3"])
        # Cancel should work on pending/running batch
        ok = service.cancel_batch(batch_id)
        assert ok is True
        batch = service.get_batch(batch_id)
        assert batch.status == "cancelled"
        # Can't cancel again
        ok2 = service.cancel_batch(batch_id)
        assert ok2 is False


def test_batch_service_rerun():
    with tempfile.TemporaryDirectory() as tmp:
        service = BatchService(tmp, max_workers=1)
        base = PipelineExecutionRequest(cool_path="/nonexistent.cool")
        batch_id = service.submit_chrom_batch(base, chromosomes=["chr1"])
        new_id = service.rerun_batch(batch_id)
        assert new_id is not None
        assert new_id != batch_id
        assert service.get_batch(new_id) is not None


def test_batch_service_progress_callback():
    progress_events = []
    with tempfile.TemporaryDirectory() as tmp:
        service = BatchService(tmp, max_workers=1)
        service.on_progress(lambda bid, status, done, total: progress_events.append((bid, status, done, total)))
        base = PipelineExecutionRequest(cool_path="/nonexistent.cool")
        service.submit_chrom_batch(base, chromosomes=["chr1"])
        for _ in range(30):
            if len(progress_events) >= 1:
                break
            time.sleep(0.3)
        assert len(progress_events) >= 1


def test_cancel_batch_api(client):
    resp = client.post("/api/v1/batches/nonexistent/cancel")
    assert resp.status_code == 400


def test_rerun_batch_api_not_found(client):
    resp = client.post("/api/v1/batches/nonexistent/rerun")
    assert resp.status_code == 404


def test_config_snapshot_in_run_record():
    with tempfile.TemporaryDirectory() as tmp:
        from loopse.repository.run_record_repository import RunRecordRepository
        from loopse.schema.pipeline_schema import PipelineExecutionResult

        repo = RunRecordRepository(str(Path(tmp) / "test.db"))
        result = PipelineExecutionResult(
            output_dir="/tmp/out", elapsed=1.0, loops_detected=3,
            metrics={"summary": {"f1": 0.5}},
        )
        config = {"tensor": {"rank": 8}, "detector": {"fdr_threshold": 0.05}}
        run_id = repo.save(result, cool_path="/a.cool", chrom="chr21", config=config)
        record = repo.get(run_id)
        repo.close()
        assert record["config_json"] is not None
        import json
        saved_config = json.loads(record["config_json"])
        assert saved_config["tensor"]["rank"] == 8
