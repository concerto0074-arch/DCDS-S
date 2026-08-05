"""RunRecordRepository — 运行记录持久化

将每次管线执行的结果索引持久化到 SQLite,
支持按 run_id / chrom / 时间范围查询历史运行
"""

import json
import logging
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

logger = logging.getLogger("loopse")

from ..schema.pipeline_schema import PipelineExecutionResult


class RunRecordRepository:
    def __init__(self, db_path: str = "runs.db"):
        self.db_path = Path(db_path)
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._init_db()

    def _init_db(self):
        self._conn.execute("""
            CREATE TABLE IF NOT EXISTS run_records (
                run_id TEXT PRIMARY KEY,
                chrom TEXT NOT NULL,
                cool_path TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'completed',
                loops_detected INTEGER NOT NULL DEFAULT 0,
                elapsed REAL NOT NULL DEFAULT 0.0,
                output_dir TEXT NOT NULL DEFAULT '',
                metrics_json TEXT,
                config_json TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
        """)
        # Migration: add config_json column if missing (existing DBs)
        try:
            self._conn.execute("SELECT config_json FROM run_records LIMIT 1")
        except sqlite3.OperationalError:
            self._conn.execute("ALTER TABLE run_records ADD COLUMN config_json TEXT")
            self._conn.commit()
            logger.info("Migrated run_records: added config_json column")
        self._conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_run_records_chrom
            ON run_records(chrom)
        """)
        self._conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_run_records_created
            ON run_records(created_at)
        """)
        self._conn.commit()

    def close(self):
        self._conn.close()

    def save(self, result: PipelineExecutionResult, *,
             cool_path: str = "",
             chrom: str = "chr21",
             run_id: Optional[str] = None,
             config: Optional[Dict] = None) -> str:
        run_id = run_id or str(uuid.uuid4())
        now = datetime.now(timezone.utc).isoformat()
        metrics_json = json.dumps(result.metrics, default=float)
        config_json = json.dumps(config, default=float) if config else None

        self._conn.execute("""
            INSERT OR REPLACE INTO run_records
                (run_id, chrom, cool_path, status, loops_detected,
                 elapsed, output_dir, metrics_json, config_json, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            run_id,
            chrom,
            cool_path,
            "completed",
            result.loops_detected,
            result.elapsed,
            result.output_dir,
            metrics_json,
            config_json,
            now,
            now,
        ))
        self._conn.commit()
        return run_id

    def get(self, run_id: str) -> Optional[Dict]:
        self._conn.row_factory = sqlite3.Row
        row = self._conn.execute(
            "SELECT * FROM run_records WHERE run_id = ?", (run_id,)
        ).fetchone()
        if row is None:
            return None
        return dict(row)

    def list_runs(self, *,
                  chrom: Optional[str] = None,
                  limit: int = 50,
                  offset: int = 0) -> List[Dict]:
        self._conn.row_factory = sqlite3.Row
        if chrom:
            rows = self._conn.execute(
                "SELECT * FROM run_records WHERE chrom = ? ORDER BY created_at DESC LIMIT ? OFFSET ?",
                (chrom, limit, offset),
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM run_records ORDER BY created_at DESC LIMIT ? OFFSET ?",
                (limit, offset),
            ).fetchall()
        return [dict(r) for r in rows]

    def delete(self, run_id: str) -> bool:
        cursor = self._conn.execute(
            "DELETE FROM run_records WHERE run_id = ?", (run_id,)
        )
        self._conn.commit()
        return cursor.rowcount > 0
