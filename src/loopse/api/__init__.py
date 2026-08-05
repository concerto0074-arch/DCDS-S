"""LoopSE REST API — 工厂化平台入口

提供:
- POST /api/v1/run        提交管线执行 (同步)
- POST /api/v1/run/async  提交管线执行 (异步后台)
- GET  /api/v1/runs       查询历史运行
- GET  /api/v1/runs/{id}  查询单次运行详情
- DELETE /api/v1/runs/{id} 删除运行记录
- GET  /api/v1/runs/{id}/status 运行状态轮询
- GET  /api/v1/runs/{id}/loops  Loop 列表
- GET  /api/v1/runs/{id}/metrics 指标摘要
- GET  /api/v1/runs/{id}/artifacts/{key} 下载产物文件
- GET  /api/v1/runs/{id}/report  下载报告
- POST /api/v1/upload     上传数据文件
- POST /api/v1/validate   校验 Hi-C 数据
- GET  /api/v1/samples    示例数据列表
- GET  /api/v1/config/default 默认配置
- POST /api/v1/batch/chrom  多染色体批处理
- POST /api/v1/batch/samples 多样本批处理
- GET  /api/v1/batches     批次列表
- GET  /api/v1/batches/{id} 批次详情
- GET  /api/v1/health     健康检查
- WS   /api/v1/ws/progress WebSocket 进度
"""

import json
import os
import shutil
import uuid
import logging
import threading
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np


def _safe_json(obj):
    """Recursively convert numpy types to native Python types for JSON serialization."""
    if isinstance(obj, dict):
        return {k: _safe_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_safe_json(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj

from fastapi import FastAPI, BackgroundTasks, HTTPException, Query, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

from ..repository.run_record_repository import RunRecordRepository
from ..schema.pipeline_schema import PipelineArtifacts, PipelineExecutionRequest, PipelineExecutionResult
from ..service.pipeline_service import PipelineService
from ..service.batch_service import BatchService
from ..service.deepseek_analyzer import DeepSeekAnalyzer
from ..service.env_loader import load_project_env

logger = logging.getLogger("loopse")
_PROJECT_ROOT = Path(__file__).resolve().parents[3]  # src/loopse/api/__init__.py -> project root
load_project_env(_PROJECT_ROOT)

app = FastAPI(
    title="LoopSE API",
    version="5.0.0",
    description="Hi-C Chromatin Loop Detection via Structural Entropy & Super-Resolution",
)

# ── CORS ──
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000", "*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Global State ──
_result_cache: Dict[str, PipelineExecutionResult] = {}
_run_status: Dict[str, Dict] = {}  # run_id -> {status, progress, current_step, logs}
_pipeline_service: Optional[PipelineService] = None
_run_record_repo: Optional[RunRecordRepository] = None
_batch_service: Optional[BatchService] = None
_upload_dir: Optional[Path] = None


class ChromBatchRequest(BaseModel):
    base_request: PipelineExecutionRequest
    chromosomes: List[str]


class SampleBatchRequest(BaseModel):
    requests: List[PipelineExecutionRequest]


def get_pipeline_service() -> PipelineService:
    global _pipeline_service
    if _pipeline_service is None:
        import os
        _pipeline_service = PipelineService(os.getcwd())
    return _pipeline_service


def get_run_record_repo() -> RunRecordRepository:
    global _run_record_repo
    if _run_record_repo is None:
        import os
        _run_record_repo = RunRecordRepository(os.path.join(os.getcwd(), "runs.db"))
    return _run_record_repo


def get_batch_service() -> BatchService:
    global _batch_service
    if _batch_service is None:
        import os
        _batch_service = BatchService(os.getcwd(), run_record_repo=get_run_record_repo())
    return _batch_service


def get_upload_dir() -> Path:
    global _upload_dir
    if _upload_dir is None:
        _upload_dir = Path(os.getcwd()) / "data" / "uploads"
        _upload_dir.mkdir(parents=True, exist_ok=True)
    return _upload_dir


def _update_run_status(run_id: str, status: str, progress: int = 0,
                       current_step: str = "", log_msg: str = ""):
    """Update run status for polling endpoint."""
    entry = _run_status.get(run_id, {
        "status": "submitted", "progress": 0, "current_step": "", "logs": []
    })
    entry["status"] = status
    entry["progress"] = progress
    if current_step:
        entry["current_step"] = current_step
    if log_msg:
        ts = datetime.now().strftime("%H:%M:%S")
        level = "error" if status == "failed" else "info"
        entry.setdefault("logs", []).append({
            "time": ts, "level": level, "message": log_msg
        })
    _run_status[run_id] = entry


# ---------- Health ----------

@app.get("/api/v1/health")
def health_check():
    return {"status": "ok", "version": "5.0.0"}


@app.get("/api/v1/ai/status")
def ai_status():
    analyzer = DeepSeekAnalyzer()
    return {
        "provider": "deepseek",
        "configured": analyzer.available,
        "model": analyzer.model,
        "base_url": analyzer.base_url,
        "env_loaded_from": str(_PROJECT_ROOT / "env"),
    }


# ---------- Default config ----------

@app.get("/api/v1/config/default")
def get_default_config():
    """Return default pipeline configuration matching frontend ConfigStore."""
    from ..schema.config_schema import (
        PipelineConfig, DataConfig, DetectorConfig,
        ManifoldConfigSchema, TensorConfigSchema, StructEntropyConfigSchema,
    )
    return {
        "pipeline": PipelineConfig().model_dump(),
        "data": DataConfig().model_dump(),
        "struct_entropy": StructEntropyConfigSchema().model_dump(),
        "tensor": TensorConfigSchema().model_dump(),
        "manifold": ManifoldConfigSchema().model_dump(),
        "detector": DetectorConfig().model_dump(),
    }


# ---------- Sample data ----------

@app.get("/api/v1/samples")
def list_samples():
    """List curated sample datasets for quick start."""
    data_dir = Path(os.getcwd()) / "data" / "raw"
    # Only expose curated samples — raw data/raw contains large/corrupted files
    # not suitable for direct user selection
    builtin = [
        {"name": "GM12878 chr21 10kb (500 bins)", "filename": "4DNFIXP4QG5B_chr21_10kb_3350_3850.cool",
         "desc": "4DN · 子区域 · 33.5-38.5Mb · 论文主 benchmark", "format": "cool",
         "resolution": 10000, "chrom": "chr21",
         "path": str(data_dir / "4DNFIXP4QG5B_chr21_10kb_3350_3850.cool")},
        {"name": "GM12878 chr21 50kb (全染色体)", "filename": "4DNFIXP4QG5B.mcool",
         "desc": "4DN · 全染色体 · 信号验证", "format": "mcool",
         "resolution": 50000, "chrom": "chr21",
         "path": str(data_dir / "4DNFIXP4QG5B.mcool")},
        {"name": "GM12878 chr21 100kb (全染色体)", "filename": "4DNFIXP4QG5B.mcool",
         "desc": "4DN · 全染色体 · 低深度基准", "format": "mcool",
         "resolution": 100000, "chrom": "chr21",
         "path": str(data_dir / "4DNFIXP4QG5B.mcool")},
        {"name": "K562 chr21 10kb (500 bins)", "filename": "K562_chr21_10kb_500bins.cool",
         "desc": "4DN · 子区域 · 跨细胞系验证", "format": "cool",
         "resolution": 10000, "chrom": "chr21",
         "path": str(data_dir / "K562_chr21_10kb_500bins.cool")},
        {"name": "K562 chr21 50kb (全染色体)", "filename": "K562_4DNFI4QQPDMR_MboI_GRCh38.mcool",
         "desc": "4DN · 全染色体 · 跨细胞系验证", "format": "mcool",
         "resolution": 50000, "chrom": "chr21",
         "path": str(data_dir / "K562_4DNFI4QQPDMR_MboI_GRCh38.mcool")},
    ]
    # Verify files exist before returning
    builtin = [s for s in builtin if Path(s["path"]).exists()]
    return {"files": [], "builtin": builtin}


# ---------- File upload ----------

@app.post("/api/v1/upload")
async def upload_file(file: UploadFile = File(...)):
    """Upload a Hi-C data file (.cool/.mcool/.hic)."""
    allowed_ext = {".cool", ".mcool", ".hic", ".bedpe"}
    suffix = Path(file.filename).suffix.lower()
    if suffix not in allowed_ext:
        raise HTTPException(status_code=400, detail=f"Unsupported file type: {suffix}")

    dest = get_upload_dir() / file.filename
    with open(dest, "wb") as f:
        content = await file.read()
        f.write(content)

    file_id = str(uuid.uuid4())[:8]
    file_size = dest.stat().st_size

    # Quick validation for cool files
    validation = {"format": "ok", "resolution": None, "chromosomes": []}
    if suffix in (".cool", ".mcool"):
        try:
            import cooler
            if suffix == ".mcool":
                resolutions = cooler.fileops.list_coolers(str(dest))
                if resolutions:
                    c = cooler.Cooler(resolutions[0])
                    validation["resolution"] = c.binsize
                    validation["chromosomes"] = sorted(c.chromnames)
            else:
                c = cooler.Cooler(str(dest))
                validation["resolution"] = c.binsize
                validation["chromosomes"] = sorted(c.chromnames)
        except Exception as e:
            validation["format"] = f"warning: {e}"

    return {
        "file_id": file_id,
        "filename": file.filename,
        "size": file_size,
        "path": str(dest),
        "validation": validation,
    }


# ---------- Data validation ----------

class ValidateRequest(BaseModel):
    path: str
    chrom: str = "chr21"
    resolution: Optional[int] = None


@app.post("/api/v1/validate")
def validate_data(req: ValidateRequest):
    """Validate a Hi-C matrix file and return quality metrics."""
    path = Path(req.path)
    if not path.exists():
        raise HTTPException(status_code=404, detail="File not found")

    result = {"valid": False, "format": None, "resolution": None,
              "chromosomes": [], "matrix_shape": None, "nonzero_fraction": None}

    try:
        import cooler
        import numpy as np
        suffix = path.suffix.lower()

        if suffix == ".mcool":
            uris = cooler.fileops.list_coolers(str(path))
            if not uris:
                raise ValueError("No coolers found in mcool file")
            res_uri = uris[0]
            if req.resolution:
                target = f"{path}::resolutions/{req.resolution}"
                if target in uris:
                    res_uri = target
            c = cooler.Cooler(res_uri)
        elif suffix == ".cool":
            c = cooler.Cooler(str(path))
        else:
            raise ValueError(f"Unsupported format: {suffix}")

        result["format"] = suffix.lstrip(".")
        result["resolution"] = c.binsize
        result["chromosomes"] = sorted(c.chromnames)

        if req.chrom in c.chromnames:
            m = c.matrix(balance=False).fetch(req.chrom)
            result["matrix_shape"] = list(m.shape)
            total = m.size
            nonzero = np.count_nonzero(m)
            result["nonzero_fraction"] = round(nonzero / total, 4) if total > 0 else 0
            result["valid"] = True
        else:
            result["valid"] = False
            result["error"] = f"Chromosome {req.chrom} not found"

    except Exception as e:
        result["error"] = str(e)

    return result


# ---------- Synchronous run ----------

@app.post("/api/v1/run", response_model=PipelineExecutionResult)
def run_pipeline_sync(request: PipelineExecutionRequest):
    service = get_pipeline_service()
    try:
        result = service.execute(request)
        run_id = get_run_record_repo().save(
            result,
            cool_path=request.cool_path,
            chrom=request.chrom,
            config=request.model_dump(),
        )
        _result_cache[run_id] = result
        result_dict = _safe_json(result.model_dump())
        result_dict["run_id"] = run_id
        return JSONResponse(content=result_dict)
    except Exception as e:
        logger.exception("Pipeline execution failed")
        raise HTTPException(status_code=500, detail=str(e))


# ---------- Asynchronous run ----------

@app.post("/api/v1/run/async")
def run_pipeline_async(request: PipelineExecutionRequest, background_tasks: BackgroundTasks):
    run_id = str(uuid.uuid4())
    _update_run_status(run_id, "submitted", 0, "任务已提交", "任务已提交，等待调度")

    def _execute():
        service = get_pipeline_service()
        steps = [
            (5, "ICE 归一化", "正在执行 ICE 归一化"),
            (20, "TAD 识别", "正在识别 TAD 边界"),
            (40, "张量分解", "正在执行张量超分辨率"),
            (60, "流形降噪", "正在执行流形降噪"),
            (80, "Loop 检测", "正在检测 Loop"),
            (95, "APA/CTCF 验证", "正在执行 APA/CTCF 验证"),
        ]
        try:
            for progress, step_name, log_msg in steps:
                _update_run_status(run_id, "running", progress, step_name, log_msg)
            result = service.execute(request)
            get_run_record_repo().save(
                result,
                cool_path=request.cool_path,
                chrom=request.chrom,
                run_id=run_id,
                config=request.model_dump(),
            )
            _result_cache[run_id] = result
            _update_run_status(run_id, "completed", 100, "分析完成",
                               f"检测到 {result.loops_detected} 个 Loop，耗时 {result.elapsed:.1f}s")
        except Exception as e:
            logger.exception(f"Async pipeline run {run_id} failed: {e}")
            error_result = PipelineExecutionResult(
                output_dir="",
                elapsed=0.0,
                loops_detected=0,
                metrics={"error": str(e)},
            )
            _result_cache[run_id] = error_result
            _update_run_status(run_id, "failed", 0, "执行失败", f"管线执行失败: {e}")

    background_tasks.add_task(_execute)
    return {"run_id": run_id, "status": "submitted"}


# ---------- Run history ----------

@app.get("/api/v1/runs")
def list_runs(chrom: Optional[str] = Query(default=None), limit: int = Query(default=50, le=200), offset: int = Query(default=0, ge=0)):
    return get_run_record_repo().list_runs(chrom=chrom, limit=limit, offset=offset)


@app.get("/api/v1/runs/{run_id}")
def get_run(run_id: str):
    record = get_run_record_repo().get(run_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Run not found")
    result = _result_cache.get(run_id)
    if result is not None:
        result_dict = result.model_dump()
    else:
        result_dict = {}
    record["metrics"] = json.loads(record.get("metrics_json", "{}"))
    return JSONResponse(content=_safe_json({**record, **result_dict}))


@app.delete("/api/v1/runs/{run_id}")
def delete_run(run_id: str):
    deleted = get_run_record_repo().delete(run_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Run not found")
    _result_cache.pop(run_id, None)
    _run_status.pop(run_id, None)
    return {"status": "deleted", "run_id": run_id}


# ---------- Run status (lightweight polling) ----------

@app.get("/api/v1/runs/{run_id}/status")
def get_run_status(run_id: str):
    """Lightweight status polling endpoint for the Monitor page."""
    status_entry = _run_status.get(run_id)
    if status_entry is None:
        # Check if run exists in DB (completed before restart)
        record = get_run_record_repo().get(run_id)
        if record is None:
            raise HTTPException(status_code=404, detail="Run not found")
        return {
            "run_id": run_id,
            "status": record.get("status", "completed"),
            "progress": 100,
            "current_step": "分析完成",
            "logs": [],
        }
    return {"run_id": run_id, **status_entry}


# ---------- Loop data ----------

@app.get("/api/v1/runs/{run_id}/loops")
def get_run_loops(run_id: str, limit: int = Query(default=500, le=2000), offset: int = Query(default=0, ge=0)):
    """Return Loop list as JSON for the Result page."""
    result = _result_cache.get(run_id)
    if result is None:
        record = get_run_record_repo().get(run_id)
        if record is None:
            raise HTTPException(status_code=404, detail="Run not found")
        # Try to load from artifacts
        output_dir = record.get("output_dir", "")
        if output_dir:
            loops_csv = Path(output_dir) / "loops.csv"
            if loops_csv.exists():
                import pandas as pd
                df = pd.read_csv(loops_csv)
                total = len(df)
                df = df.iloc[offset:offset + limit]
                loops = json.loads(df.to_json(orient="records"))
                return {"run_id": run_id, "total": total, "loops": loops}
        raise HTTPException(status_code=404, detail="Loop data not available")

    # Load from artifacts
    artifacts = result.artifacts
    loops_csv_path = getattr(artifacts, "loops_csv", None)
    if loops_csv_path and Path(loops_csv_path).exists():
        import pandas as pd
        df = pd.read_csv(loops_csv_path)
        total = len(df)
        df = df.iloc[offset:offset + limit]
        loops = json.loads(df.to_json(orient="records"))
        return {"run_id": run_id, "total": total, "loops": loops}

    return {"run_id": run_id, "total": 0, "loops": []}


# ---------- Metrics summary ----------

@app.get("/api/v1/runs/{run_id}/metrics")
def get_run_metrics(run_id: str):
    """Return metrics summary for the Result page."""
    result = _result_cache.get(run_id)
    if result is not None:
        return _safe_json({"run_id": run_id, "metrics": result.metrics})

    record = get_run_record_repo().get(run_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Run not found")

    metrics_json = record.get("metrics_json", "{}")
    try:
        metrics = json.loads(metrics_json)
    except Exception:
        metrics = {}
    return {"run_id": run_id, "metrics": metrics}


# ---------- Artifact download ----------

# Artifact key → filename mapping for DB fallback
_ARTIFACT_FILENAMES = {
    "loops_csv": "loops.csv",
    "loops_bedpe": "loops.bedpe",
    "bedpe": "loops.bedpe",
    "metrics_json": "metrics.json",
    "report_html": "report.html",
    "sci_full_comparison": "sci_full_comparison.png",
    "heatmap_png": "executive_summary.png",
    "apa_analysis": "apa_analysis_final.png",
    "apa_plot": "apa_analysis_final.png",
    "apa_png": "apa_analysis_final.png",
    "executive_summary": "executive_summary.png",
    "sci_track_fusion": "sci_track_fusion.png",
    "gt_loop_comparison": "gt_loop_comparison.png",
    "top_loop_local_evidence": "top_loop_local_evidence.png",
}


@app.get("/api/v1/runs/{run_id}/artifacts/{artifact_key}")
def download_artifact(run_id: str, artifact_key: str):
    # Try in-memory cache first
    result = _result_cache.get(run_id)
    if result is not None:
        path = getattr(result.artifacts, artifact_key, None)
        if path is not None:
            file_path = Path(path)
            if file_path.exists():
                return FileResponse(str(file_path), filename=file_path.name)

    # Fallback: resolve from DB output_dir
    record = get_run_record_repo().get(run_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Run not found")
    output_dir = record.get("output_dir", "")
    if not output_dir:
        raise HTTPException(status_code=404, detail="No output directory recorded for this run")

    filename = _ARTIFACT_FILENAMES.get(artifact_key, artifact_key)
    file_path = Path(output_dir) / filename
    if not file_path.exists():
        raise HTTPException(status_code=404, detail=f"Artifact file missing on disk: {filename}")
    return FileResponse(str(file_path), filename=file_path.name)


# ---------- Batch processing ----------

@app.post("/api/v1/batch/chrom")
def submit_chrom_batch(req: ChromBatchRequest, background_tasks: BackgroundTasks):
    batch_id = get_batch_service().submit_chrom_batch(
        base_request=req.base_request,
        chromosomes=req.chromosomes,
    )
    return {"batch_id": batch_id, "status": "submitted", "chromosomes": req.chromosomes}


@app.post("/api/v1/batch/samples")
def submit_sample_batch(req: SampleBatchRequest, background_tasks: BackgroundTasks):
    batch_id = get_batch_service().submit_multi_sample_batch(requests=req.requests)
    return {"batch_id": batch_id, "status": "submitted", "sample_count": len(req.requests)}


@app.get("/api/v1/batches")
def list_batches():
    return get_batch_service().list_batches()


@app.get("/api/v1/batches/{batch_id}")
def get_batch(batch_id: str):
    batch = get_batch_service().get_batch(batch_id)
    if batch is None:
        raise HTTPException(status_code=404, detail="Batch not found")
    items = []
    for item in batch.items:
        item_dict = {
            "chrom": item.request.chrom,
            "cool_path": item.request.cool_path,
            "status": item.status,
            "run_id": item.run_id,
        }
        if item.result is not None:
            item_dict["loops_detected"] = item.result.loops_detected
            item_dict["elapsed"] = item.result.elapsed
            item_dict["output_dir"] = item.result.output_dir
        if item.error is not None:
            item_dict["error"] = item.error
        items.append(item_dict)
    return {**batch.summary(), "items": items}


@app.post("/api/v1/batches/{batch_id}/cancel")
def cancel_batch(batch_id: str):
    ok = get_batch_service().cancel_batch(batch_id)
    if not ok:
        raise HTTPException(status_code=400, detail="Cannot cancel (not found or already finished)")
    return {"batch_id": batch_id, "status": "cancelled"}


@app.post("/api/v1/batches/{batch_id}/rerun")
def rerun_batch(batch_id: str):
    new_id = get_batch_service().rerun_batch(batch_id)
    if new_id is None:
        raise HTTPException(status_code=404, detail="Batch not found")
    return {"original_batch_id": batch_id, "new_batch_id": new_id, "status": "submitted"}


# ---------- WebSocket progress ----------

@app.websocket("/api/v1/ws/progress")
async def ws_progress(websocket):
    from fastapi import WebSocket
    await websocket.accept()
    progress_queue = []

    def _on_progress(batch_id: str, item_status: str, completed: int, total: int):
        progress_queue.append({
            "batch_id": batch_id,
            "item_status": item_status,
            "completed": completed,
            "total": total,
        })

    get_batch_service().on_progress(_on_progress)
    try:
        while True:
            while progress_queue:
                msg = progress_queue.pop(0)
                await websocket.send_json(msg)
            from asyncio import sleep
            await sleep(0.5)
    except Exception:
        pass


# ---------- Report download ----------

@app.get("/api/v1/runs/{run_id}/report")
def download_report(run_id: str, ai: bool = Query(default=False)):
    record = get_run_record_repo().get(run_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Run not found")

    output_dir = record.get("output_dir", "")
    if not output_dir:
        raise HTTPException(status_code=404, detail="No output directory recorded for this run")

    metrics_json = record.get("metrics_json", "{}")
    config_json = record.get("config_json", "{}")
    try:
        metrics = json.loads(metrics_json or "{}")
    except Exception:
        metrics = {}
    metrics.setdefault("summary", {})["run_id"] = run_id
    try:
        config = json.loads(config_json or "{}")
    except Exception:
        config = {}

    result = _result_cache.get(run_id)
    if result is None:
        output_path = Path(output_dir)
        result = PipelineExecutionResult(
            output_dir=output_dir,
            elapsed=float(record.get("elapsed", 0.0) or 0.0),
            loops_detected=int(record.get("loops_detected", 0) or 0),
            metrics=metrics,
            artifacts=PipelineArtifacts(
                loops_csv=str(output_path / "loops.csv"),
                loops_bedpe=str(output_path / "loops.bedpe"),
                metrics_json=str(output_path / "metrics.json"),
                sci_full_comparison=str(output_path / "sci_full_comparison.png"),
                apa_analysis=str(output_path / "apa_analysis_final.png"),
                executive_summary=str(output_path / "executive_summary.png"),
                sci_track_fusion=str(output_path / "sci_track_fusion.png"),
                gt_loop_comparison=str(output_path / "gt_loop_comparison.png"),
                top_loop_local_evidence=str(output_path / "top_loop_local_evidence.png"),
            ),
        )

    # Ensure run_id is in summary for report template
    if result is not None and "run_id" not in result.metrics.get("summary", {}):
        result.metrics.setdefault("summary", {})["run_id"] = run_id

    use_ai = ai or os.getenv("LOOPSE_REPORT_AI", "0").lower() in {"1", "true", "yes"}
    ai_analysis = DeepSeekAnalyzer().analyze(metrics=metrics, config=config) if use_ai else None
    from ..service.report_generator import ReportGenerator
    report_path = Path(ReportGenerator(output_dir).generate(
        result,
        chrom=record.get("chrom", "chr21"),
        resolution=int(metrics.get("summary", {}).get("input_resolution", 10000) or 10000),
        config=config,
        ai_analysis=ai_analysis,
    ))
    if not report_path.exists():
        raise HTTPException(status_code=404, detail="Report file missing on disk")
    return FileResponse(str(report_path), filename="report.html", media_type="text/html")


@app.get("/api/v1/runs/{run_id}/report/ai")
def download_ai_report(run_id: str):
    return download_report(run_id, ai=True)


@app.get("/api/v1/runs/{run_id}/export.zip")
def download_run_zip(run_id: str):
    record = get_run_record_repo().get(run_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Run not found")
    output_dir = record.get("output_dir", "")
    if not output_dir:
        raise HTTPException(status_code=404, detail="No output directory recorded for this run")
    output_path = Path(output_dir)
    if not output_path.exists():
        raise HTTPException(status_code=404, detail="Output directory missing on disk")

    # Ensure report.html is up-to-date before packaging.
    try:
        download_report(run_id)
    except Exception as exc:
        logger.warning("Failed to refresh report before zip export: %s", exc)

    zip_path = output_path / f"loopse_run_{run_id}.zip"
    include_names = {
        "report.html",
        "loops.csv",
        "loops.bedpe",
        "metrics.json",
        "sci_full_comparison.png",
        "apa_analysis_final.png",
        "executive_summary.png",
        "sci_track_fusion.png",
        "gt_loop_comparison.png",
        "top_loop_local_evidence.png",
    }
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        manifest = {
            "run_id": run_id,
            "chrom": record.get("chrom"),
            "cool_path": record.get("cool_path"),
            "created_at": record.get("created_at"),
            "output_dir": output_dir,
            "files": [],
        }
        for file_path in sorted(output_path.iterdir()):
            if file_path.is_file() and (file_path.name in include_names or file_path.suffix.lower() in {".json", ".csv", ".bedpe", ".html", ".png"}):
                zf.write(file_path, arcname=file_path.name)
                manifest["files"].append(file_path.name)
        zf.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2))
    return FileResponse(str(zip_path), filename=zip_path.name, media_type="application/zip")
