"""BatchService — 批处理编排服务

支持:
- 多染色体并行执行
- 多样本串行/并行执行
- 批次状态追踪
- 批次取消 / 重跑
- 进度回调 (WebSocket 兼容)
- 结果汇总
"""

import time
import logging
import threading
from concurrent.futures import ThreadPoolExecutor, Future
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional
from pathlib import Path

from ..schema.pipeline_schema import PipelineExecutionRequest, PipelineExecutionResult
from ..service.pipeline_service import PipelineService

logger = logging.getLogger("loopse")

ProgressCallback = Callable[[str, str, int, int], None]  # (batch_id, item_status, completed, total)


@dataclass
class BatchItem:
    request: PipelineExecutionRequest
    run_id: Optional[str] = None
    status: str = "pending"
    result: Optional[PipelineExecutionResult] = None
    error: Optional[str] = None
    started_at: Optional[float] = None
    completed_at: Optional[float] = None


@dataclass
class BatchStatus:
    batch_id: str
    items: List[BatchItem] = field(default_factory=list)
    status: str = "pending"
    created_at: float = field(default_factory=time.time)
    completed_at: Optional[float] = None
    _cancel_event: threading.Event = field(default_factory=threading.Event, repr=False)

    @property
    def total(self) -> int:
        return len(self.items)

    @property
    def completed(self) -> int:
        return sum(1 for i in self.items if i.status == "completed")

    @property
    def failed(self) -> int:
        return sum(1 for i in self.items if i.status == "failed")

    @property
    def cancelled(self) -> int:
        return sum(1 for i in self.items if i.status == "cancelled")

    def summary(self) -> Dict:
        from datetime import datetime
        return {
            "batch_id": self.batch_id,
            "status": self.status,
            "total": self.total,
            "completed": self.completed,
            "failed": self.failed,
            "cancelled": self.cancelled,
            "pending": self.total - self.completed - self.failed - self.cancelled,
            "created_at": datetime.fromtimestamp(self.created_at).isoformat(timespec="seconds") if self.created_at else None,
            "completed_at": datetime.fromtimestamp(self.completed_at).isoformat(timespec="seconds") if self.completed_at else None,
        }


class BatchService:
    def __init__(self, project_root: str, max_workers: int = 2, run_record_repo=None):
        self.project_root = project_root
        self.max_workers = max_workers
        self._batches: Dict[str, BatchStatus] = {}
        self._pipeline_service = PipelineService(project_root)
        self._progress_callbacks: List[ProgressCallback] = []
        self._executor: Optional[ThreadPoolExecutor] = None
        self._batch_futures: Dict[str, Future] = {}
        self._run_record_repo = run_record_repo  # Optional: persist run_id for each item

    def on_progress(self, callback: ProgressCallback):
        self._progress_callbacks.append(callback)

    def _notify_progress(self, batch_id: str, item_status: str, completed: int, total: int):
        for cb in self._progress_callbacks:
            try:
                cb(batch_id, item_status, completed, total)
            except Exception as e:
                logger.warning(f"Progress callback error: {e}")

    def submit_chrom_batch(
        self,
        base_request: PipelineExecutionRequest,
        chromosomes: List[str],
    ) -> str:
        import uuid

        batch_id = str(uuid.uuid4())[:8]
        items = []
        for chrom in chromosomes:
            req = base_request.model_copy(update={"chrom": chrom})
            items.append(BatchItem(request=req))

        batch = BatchStatus(batch_id=batch_id, items=items)
        self._batches[batch_id] = batch

        self._start_batch(batch_id)
        return batch_id

    def submit_multi_sample_batch(
        self,
        requests: List[PipelineExecutionRequest],
    ) -> str:
        import uuid

        batch_id = str(uuid.uuid4())[:8]
        items = [BatchItem(request=req) for req in requests]
        batch = BatchStatus(batch_id=batch_id, items=items)
        self._batches[batch_id] = batch

        self._start_batch(batch_id)
        return batch_id

    def get_batch(self, batch_id: str) -> Optional[BatchStatus]:
        return self._batches.get(batch_id)

    def list_batches(self) -> List[Dict]:
        return [b.summary() for b in self._batches.values()]

    def cancel_batch(self, batch_id: str) -> bool:
        batch = self._batches.get(batch_id)
        if batch is None:
            return False
        if batch.status not in ("pending", "running"):
            return False
        batch._cancel_event.set()
        batch.status = "cancelled"
        for item in batch.items:
            if item.status == "pending":
                item.status = "cancelled"
        logger.info(f"Batch {batch_id} cancelled")
        return True

    def rerun_batch(self, batch_id: str) -> Optional[str]:
        batch = self._batches.get(batch_id)
        if batch is None:
            return None
        import uuid
        new_id = str(uuid.uuid4())[:8]
        items = [BatchItem(request=item.request) for item in batch.items]
        new_batch = BatchStatus(batch_id=new_id, items=items)
        self._batches[new_id] = new_batch
        self._start_batch(new_id)
        logger.info(f"Batch {batch_id} rerun as {new_id}")
        return new_id

    def _start_batch(self, batch_id: str):
        if self._executor is None:
            self._executor = ThreadPoolExecutor(max_workers=self.max_workers)
        future = self._executor.submit(self._run_batch, batch_id)
        self._batch_futures[batch_id] = future

    def _run_batch(self, batch_id: str):
        batch = self._batches[batch_id]
        batch.status = "running"
        batch._cancel_event.clear()

        for idx, item in enumerate(batch.items):
            if batch._cancel_event.is_set():
                item.status = "cancelled"
                continue
            if item.status in ("completed", "failed", "cancelled"):
                continue

            item.started_at = time.time()
            try:
                result = self._pipeline_service.execute(item.request)
                item.result = result
                item.status = "completed"
                # Persist run record so frontend can link to result page
                if self._run_record_repo is not None:
                    try:
                        run_id = self._run_record_repo.save(
                            result,
                            cool_path=item.request.cool_path,
                            chrom=item.request.chrom,
                            config=item.request.model_dump(),
                        )
                        item.run_id = run_id
                    except Exception as save_err:
                        logger.warning(f"Failed to persist batch item run record: {save_err}")
            except Exception as e:
                logger.exception(f"Batch item failed: {e}")
                item.error = str(e)
                item.status = "failed"
            finally:
                item.completed_at = time.time()

            done = batch.completed + batch.failed
            self._notify_progress(batch_id, item.status, done, batch.total)

        if batch._cancel_event.is_set():
            batch.status = "cancelled"
        elif batch.failed == 0:
            batch.status = "completed"
        else:
            batch.status = "partial"
        batch.completed_at = time.time()
