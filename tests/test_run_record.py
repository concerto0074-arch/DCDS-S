"""Tests for RunRecordRepository — SQLite-backed run history persistence"""
import tempfile
from pathlib import Path

import pytest

from loopse.repository.run_record_repository import RunRecordRepository
from loopse.schema.pipeline_schema import PipelineExecutionResult


def _make_result(loops=5, elapsed=1.0) -> PipelineExecutionResult:
    return PipelineExecutionResult(
        output_dir="/tmp/out",
        elapsed=elapsed,
        loops_detected=loops,
        metrics={"summary": {"f1": 0.5}},
    )


def test_save_and_get():
    with tempfile.TemporaryDirectory() as tmp:
        repo = RunRecordRepository(str(Path(tmp) / "test.db"))
        result = _make_result()
        run_id = repo.save(result, cool_path="/a.cool", chrom="chr21")
        record = repo.get(run_id)
        repo.close()
        assert record is not None
        assert record["run_id"] == run_id
        assert record["chrom"] == "chr21"
        assert record["cool_path"] == "/a.cool"
        assert record["loops_detected"] == 5
        assert record["elapsed"] == 1.0
        assert record["status"] == "completed"


def test_get_nonexistent():
    with tempfile.TemporaryDirectory() as tmp:
        repo = RunRecordRepository(str(Path(tmp) / "test.db"))
        assert repo.get("no-such-id") is None
        repo.close()


def test_list_runs_empty():
    with tempfile.TemporaryDirectory() as tmp:
        repo = RunRecordRepository(str(Path(tmp) / "test.db"))
        runs = repo.list_runs()
        repo.close()
        assert runs == []


def test_list_runs_with_filter():
    with tempfile.TemporaryDirectory() as tmp:
        repo = RunRecordRepository(str(Path(tmp) / "test.db"))
        repo.save(_make_result(), cool_path="/a.cool", chrom="chr21")
        repo.save(_make_result(), cool_path="/b.cool", chrom="chr1")
        runs_chr21 = repo.list_runs(chrom="chr21")
        assert len(runs_chr21) == 1
        assert runs_chr21[0]["chrom"] == "chr21"
        runs_all = repo.list_runs()
        repo.close()
        assert len(runs_all) == 2


def test_delete():
    with tempfile.TemporaryDirectory() as tmp:
        repo = RunRecordRepository(str(Path(tmp) / "test.db"))
        run_id = repo.save(_make_result(), cool_path="/a.cool", chrom="chr21")
        assert repo.delete(run_id) is True
        assert repo.get(run_id) is None
        assert repo.delete("no-such-id") is False
        repo.close()


def test_save_with_explicit_run_id():
    with tempfile.TemporaryDirectory() as tmp:
        repo = RunRecordRepository(str(Path(tmp) / "test.db"))
        explicit_id = "my-custom-id-123"
        run_id = repo.save(_make_result(), cool_path="/a.cool", chrom="chr21", run_id=explicit_id)
        assert run_id == explicit_id
        assert repo.get(explicit_id) is not None
        repo.close()


def test_upsert_replaces():
    with tempfile.TemporaryDirectory() as tmp:
        repo = RunRecordRepository(str(Path(tmp) / "test.db"))
        run_id = repo.save(_make_result(loops=3), cool_path="/a.cool", chrom="chr21")
        repo.save(_make_result(loops=10), cool_path="/a.cool", chrom="chr21", run_id=run_id)
        record = repo.get(run_id)
        repo.close()
        assert record["loops_detected"] == 10
