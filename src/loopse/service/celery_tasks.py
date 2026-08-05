"""Celery integration for distributed pipeline execution

Replaces ThreadPoolExecutor with Celery task queue for:
- Horizontal scaling across workers
- Task persistence & retry
- Result backend for async status queries
- Integration with existing BatchService

Usage:
    # Start worker:
    celery -A loopse.service.celery_tasks worker --loglevel=info

    # Submit task:
    from loopse.service.celery_tasks import execute_pipeline_task
    result = execute_pipeline_task.delay(request_dict)
"""

import json
import logging
from typing import Dict, Optional

from ..schema.pipeline_schema import PipelineExecutionRequest

logger = logging.getLogger("loopse")

try:
    from celery import Celery, Task
    _HAS_CELERY = True
except ImportError:
    _HAS_CELERY = False

# Celery app instance — configure via environment variables:
# CELERY_BROKER_URL (default: redis://localhost:6379/0)
# CELERY_RESULT_BACKEND (default: redis://localhost:6379/1)
if _HAS_CELERY:
    import os
    app = Celery(
        "loopse",
        broker=os.environ.get("CELERY_BROKER_URL", "redis://localhost:6379/0"),
        backend=os.environ.get("CELERY_RESULT_BACKEND", "redis://localhost:6379/1"),
    )
    app.conf.update(
        task_serializer="json",
        result_serializer="json",
        accept_content=["json"],
        timezone="UTC",
        enable_utc=True,
        task_track_started=True,
        task_acks_late=True,
        worker_prefetch_multiplier=1,
    )


if _HAS_CELERY:
    @app.task(bind=True, name="loopse.execute_pipeline")
    def execute_pipeline_task(self, request_dict: Dict) -> Dict:
        """Execute a pipeline run as a Celery task.

        Args:
            request_dict: Serialized PipelineExecutionRequest

        Returns:
            Dict with run_id, status, loops_detected, elapsed, output_dir
        """
        from ..service.pipeline_service import PipelineService
        import os

        self.update_state(state="RUNNING", meta={"step": "initializing"})

        try:
            request = PipelineExecutionRequest(**request_dict)
            service = PipelineService(os.getcwd())

            self.update_state(state="RUNNING", meta={"step": "executing", "chrom": request.chrom})
            result = service.execute(request)

            return {
                "status": "completed",
                "loops_detected": result.loops_detected,
                "elapsed": result.elapsed,
                "output_dir": result.output_dir,
                "metrics": result.metrics,
            }
        except Exception as e:
            logger.exception(f"Celery task failed: {e}")
            self.update_state(state="FAILURE", meta={"error": str(e)})
            return {
                "status": "failed",
                "error": str(e),
            }

    @app.task(bind=True, name="loopse.execute_batch_item")
    def execute_batch_item_task(self, batch_id: str, item_index: int,
                                 request_dict: Dict) -> Dict:
        """Execute a single batch item as a Celery task."""
        result = execute_pipeline_task(request_dict)
        result["batch_id"] = batch_id
        result["item_index"] = item_index
        return result


class CeleryBatchBackend:
    """Drop-in replacement for BatchService that uses Celery workers.

    Falls back to local ThreadPoolExecutor when Celery/Redis is unavailable.
    """

    def __init__(self, project_root: str, max_workers: int = 2):
        self.project_root = project_root
        self.max_workers = max_workers
        self._use_celery = _HAS_CELERY

    def submit(self, request: PipelineExecutionRequest) -> str:
        """Submit a single pipeline execution.

        Returns:
            task_id (Celery) or run_id (local fallback)
        """
        if self._use_celery:
            result = execute_pipeline_task.delay(request.model_dump())
            return result.id
        else:
            return self._local_submit(request)

    def get_status(self, task_id: str) -> Dict:
        """Query task status."""
        if self._use_celery:
            result = app.AsyncResult(task_id)
            if result.state == "PENDING":
                return {"status": "pending"}
            elif result.state == "RUNNING":
                return {"status": "running", **result.info}
            elif result.state == "SUCCESS":
                return {"status": "completed", **result.result}
            elif result.state == "FAILURE":
                return {"status": "failed", "error": str(result.result)}
            else:
                return {"status": result.state.lower()}
        return {"status": "unknown"}

    def _local_submit(self, request: PipelineExecutionRequest) -> str:
        """Fallback: submit locally via BatchService."""
        from .batch_service import BatchService
        import uuid
        service = BatchService(self.project_root, max_workers=self.max_workers)
        batch_id = service.submit_multi_sample_batch([request])
        return batch_id
