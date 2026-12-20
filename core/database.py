"""检测结果持久化：SQLite 存储检测明细与告警记录。"""
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

from .detector import Detection


class DetectionDB:
    def __init__(self, db_path: str = "data/detections.db"):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init(self) -> None:
        with self._connect() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS detections (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    source TEXT,
                    class_id INTEGER,
                    class_name TEXT,
                    confidence REAL,
                    x1 REAL, y1 REAL, x2 REAL, y2 REAL,
                    alarm TEXT DEFAULT ''
                )
            """)

    def add_frame(self, dets: List[Detection], source: str = "",
                  alarms: Optional[List[str]] = None) -> None:
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        alarm_text = "; ".join(alarms or [])
        with self._connect() as conn:
            for d in dets:
                x1, y1, x2, y2 = d.bbox
                conn.execute(
                    "INSERT INTO detections (timestamp, source, class_id, class_name, "
                    "confidence, x1, y1, x2, y2, alarm) VALUES (?,?,?,?,?,?,?,?,?,?)",
                    (ts, source, d.class_id, d.class_name, d.confidence,
                     x1, y1, x2, y2, alarm_text),
                )

    def query(self, limit: int = 200, class_name: Optional[str] = None) -> List[Dict]:
        sql = "SELECT * FROM detections"
        params: List = []
        if class_name:
            sql += " WHERE class_name = ?"
            params.append(class_name)
        sql += " ORDER BY id DESC LIMIT ?"
        params.append(limit)
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [dict(r) for r in rows]

    def stats(self) -> Dict[str, int]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT class_name, COUNT(*) AS n FROM detections GROUP BY class_name"
            ).fetchall()
        return {r["class_name"]: r["n"] for r in rows}

    def clear(self) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM detections")
