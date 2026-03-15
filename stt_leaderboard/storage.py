"""SQLite storage for benchmark results."""

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

DEFAULT_DB_PATH = Path("data/results/results.db")

SCHEMA = """
CREATE TABLE IF NOT EXISTS benchmark_runs (
    run_id TEXT PRIMARY KEY,
    provider TEXT NOT NULL,
    model TEXT NOT NULL,
    dataset TEXT NOT NULL,
    started_at TEXT NOT NULL,
    finished_at TEXT,
    avg_wer REAL,
    avg_cer REAL,
    avg_latency REAL,
    avg_rtf REAL,
    cost_per_minute REAL,
    config_json TEXT
);

CREATE TABLE IF NOT EXISTS sample_results (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL REFERENCES benchmark_runs(run_id),
    audio_file TEXT NOT NULL,
    reference TEXT NOT NULL,
    hypothesis TEXT NOT NULL,
    wer REAL,
    cer REAL,
    latency REAL,
    rtf REAL,
    insertions INTEGER,
    deletions INTEGER,
    substitutions INTEGER,
    hits INTEGER
);
"""


def _get_connection(db_path: Path | None = None) -> sqlite3.Connection:
    """Get a database connection, creating tables if needed."""
    path = db_path or DEFAULT_DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    conn.executescript(SCHEMA)
    return conn


def save_run(
    run_id: str,
    provider: str,
    model: str,
    dataset: str,
    samples: list[dict],
    config: dict | None = None,
    db_path: Path | None = None,
) -> None:
    """Save a complete benchmark run to the database."""
    conn = _get_connection(db_path)
    try:
        now = datetime.now(timezone.utc).isoformat()

        # Compute averages
        n = len(samples)
        avg_wer = sum(s["wer"] for s in samples) / n if n else 0
        avg_cer = sum(s["cer"] for s in samples) / n if n else 0
        avg_latency = sum(s["latency_seconds"] for s in samples) / n if n else 0
        rtf_values = [s["real_time_factor"] for s in samples if s.get("real_time_factor") is not None]
        avg_rtf = sum(rtf_values) / len(rtf_values) if rtf_values else None
        cost_values = [s["cost_per_minute_usd"] for s in samples if s.get("cost_per_minute_usd") is not None]
        cost_per_min = sum(cost_values) / len(cost_values) if cost_values else None

        conn.execute(
            """INSERT INTO benchmark_runs
               (run_id, provider, model, dataset, started_at, finished_at,
                avg_wer, avg_cer, avg_latency, avg_rtf, cost_per_minute, config_json)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (run_id, provider, model, dataset, now, now,
             avg_wer, avg_cer, avg_latency, avg_rtf, cost_per_min,
             json.dumps(config) if config else None),
        )

        for s in samples:
            conn.execute(
                """INSERT INTO sample_results
                   (run_id, audio_file, reference, hypothesis,
                    wer, cer, latency, rtf,
                    insertions, deletions, substitutions, hits)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (run_id, s["audio_file"], s["reference"], s["hypothesis"],
                 s["wer"], s["cer"], s["latency_seconds"], s.get("real_time_factor"),
                 s.get("insertions", 0), s.get("deletions", 0),
                 s.get("substitutions", 0), s.get("hits", 0)),
            )

        conn.commit()
    finally:
        conn.close()


def load_leaderboard(dataset: str | None = None, db_path: Path | None = None) -> pd.DataFrame:
    """Load aggregated benchmark results as a DataFrame."""
    conn = _get_connection(db_path)
    try:
        query = "SELECT * FROM benchmark_runs"
        params: list = []
        if dataset:
            query += " WHERE dataset = ?"
            params.append(dataset)
        query += " ORDER BY avg_wer ASC"
        return pd.read_sql_query(query, conn, params=params)
    finally:
        conn.close()


def load_run_samples(run_id: str, db_path: Path | None = None) -> pd.DataFrame:
    """Load per-sample results for a specific run."""
    conn = _get_connection(db_path)
    try:
        return pd.read_sql_query(
            "SELECT * FROM sample_results WHERE run_id = ? ORDER BY id",
            conn, params=[run_id],
        )
    finally:
        conn.close()


def get_runs_list(db_path: Path | None = None) -> pd.DataFrame:
    """Get a summary list of all benchmark runs."""
    conn = _get_connection(db_path)
    try:
        return pd.read_sql_query(
            "SELECT run_id, provider, model, dataset, started_at, avg_wer, avg_cer FROM benchmark_runs ORDER BY started_at DESC",
            conn,
        )
    finally:
        conn.close()


def export_json(run_id: str, db_path: Path | None = None) -> dict:
    """Export a single run and its samples as a JSON-serializable dict."""
    conn = _get_connection(db_path)
    try:
        run = conn.execute(
            "SELECT * FROM benchmark_runs WHERE run_id = ?", (run_id,)
        ).fetchone()
        if not run:
            raise ValueError(f"Run '{run_id}' not found")

        cols = [desc[0] for desc in conn.execute("SELECT * FROM benchmark_runs LIMIT 0").description]
        run_dict = dict(zip(cols, run))

        samples_df = pd.read_sql_query(
            "SELECT * FROM sample_results WHERE run_id = ?", conn, params=[run_id]
        )
        run_dict["samples"] = samples_df.to_dict(orient="records")
        return run_dict
    finally:
        conn.close()
