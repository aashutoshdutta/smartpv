"""SQLite database layer with lightweight numpy vector search."""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Iterator

import numpy as np

from app.config import DB_PATH

VECTOR_DIM = 512
_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def embed_text(text: str, dim: int = VECTOR_DIM) -> np.ndarray:
    """Compute a normalized deterministic feature-hashing vector (zero token cost)."""
    vec = np.zeros(dim, dtype=np.float32)
    tokens = _TOKEN_RE.findall(text.lower())
    if not tokens:
        return vec

    for tok in tokens:
        idx = int.from_bytes(hashlib.blake2b(tok.encode("utf-8"), digest_size=4).digest(), "little") % dim
        vec[idx] += 1.5
        if len(tok) >= 4:
            for i in range(len(tok) - 2):
                gram = tok[i : i + 3]
                g_idx = int.from_bytes(hashlib.blake2b(gram.encode("utf-8"), digest_size=4).digest(), "little") % dim
                vec[g_idx] += 0.5

    norm = float(np.linalg.norm(vec))
    if norm > 0:
        vec /= norm
    return vec


@contextmanager
def get_conn() -> Iterator[sqlite3.Connection]:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db() -> None:
    """Create SQLite tables if they do not already exist."""
    with get_conn() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS drugs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                brand_name TEXT NOT NULL UNIQUE,
                generic_name TEXT NOT NULL DEFAULT '',
                therapeutic_area TEXT NOT NULL DEFAULT 'General',
                manufacturer TEXT NOT NULL DEFAULT 'GSK',
                fda_application_no TEXT NOT NULL DEFAULT '',
                boxed_warning TEXT NOT NULL DEFAULT '',
                warnings_summary TEXT NOT NULL DEFAULT '',
                contraindications TEXT NOT NULL DEFAULT '',
                adverse_reactions_label TEXT NOT NULL DEFAULT '',
                faers_total_reports INTEGER NOT NULL DEFAULT 0,
                faers_serious_reports INTEGER NOT NULL DEFAULT 0,
                faers_death_reports INTEGER NOT NULL DEFAULT 0,
                faers_hospitalization_reports INTEGER NOT NULL DEFAULT 0,
                top_reactions_json TEXT NOT NULL DEFAULT '[]',
                active_trials_count INTEGER NOT NULL DEFAULT 0,
                terminated_trials_count INTEGER NOT NULL DEFAULT 0,
                total_trials_count INTEGER NOT NULL DEFAULT 0,
                safety_signal_level TEXT NOT NULL DEFAULT 'Low',
                data_source_mode TEXT NOT NULL DEFAULT 'live',
                last_synced_at TEXT NOT NULL DEFAULT ''
            );

            CREATE TABLE IF NOT EXISTS trials (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                nct_id TEXT NOT NULL,
                drug_id INTEGER NOT NULL,
                title TEXT NOT NULL,
                phase TEXT NOT NULL DEFAULT 'N/A',
                status TEXT NOT NULL DEFAULT 'UNKNOWN',
                sponsor TEXT NOT NULL DEFAULT 'GlaxoSmithKline',
                conditions_json TEXT NOT NULL DEFAULT '[]',
                serious_events_count INTEGER NOT NULL DEFAULT 0,
                other_events_count INTEGER NOT NULL DEFAULT 0,
                deaths_affected INTEGER NOT NULL DEFAULT 0,
                adverse_events_json TEXT NOT NULL DEFAULT '[]',
                url TEXT NOT NULL DEFAULT '',
                last_updated TEXT NOT NULL DEFAULT '',
                UNIQUE(nct_id, drug_id),
                FOREIGN KEY(drug_id) REFERENCES drugs(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS knowledge_chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                drug_id INTEGER,
                brand_name TEXT NOT NULL DEFAULT '',
                source_type TEXT NOT NULL,
                title TEXT NOT NULL,
                content TEXT NOT NULL,
                embedding BLOB NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY(drug_id) REFERENCES drugs(id) ON DELETE CASCADE
            );
            """
        )


def upsert_drug(record: dict[str, Any]) -> int:
    """Insert or update a GSK drug record and return its id."""
    brand = record["brand_name"].strip().upper()
    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO drugs (
                brand_name, generic_name, therapeutic_area, manufacturer,
                fda_application_no, boxed_warning, warnings_summary,
                contraindications, adverse_reactions_label,
                faers_total_reports, faers_serious_reports,
                faers_death_reports, faers_hospitalization_reports,
                top_reactions_json, active_trials_count,
                terminated_trials_count, total_trials_count,
                safety_signal_level, data_source_mode, last_synced_at
            ) VALUES (
                :brand_name, :generic_name, :therapeutic_area, :manufacturer,
                :fda_application_no, :boxed_warning, :warnings_summary,
                :contraindications, :adverse_reactions_label,
                :faers_total_reports, :faers_serious_reports,
                :faers_death_reports, :faers_hospitalization_reports,
                :top_reactions_json, :active_trials_count,
                :terminated_trials_count, :total_trials_count,
                :safety_signal_level, :data_source_mode, :last_synced_at
            )
            ON CONFLICT(brand_name) DO UPDATE SET
                generic_name=excluded.generic_name,
                therapeutic_area=excluded.therapeutic_area,
                manufacturer=excluded.manufacturer,
                fda_application_no=excluded.fda_application_no,
                boxed_warning=excluded.boxed_warning,
                warnings_summary=excluded.warnings_summary,
                contraindications=excluded.contraindications,
                adverse_reactions_label=excluded.adverse_reactions_label,
                faers_total_reports=excluded.faers_total_reports,
                faers_serious_reports=excluded.faers_serious_reports,
                faers_death_reports=excluded.faers_death_reports,
                faers_hospitalization_reports=excluded.faers_hospitalization_reports,
                top_reactions_json=excluded.top_reactions_json,
                active_trials_count=excluded.active_trials_count,
                terminated_trials_count=excluded.terminated_trials_count,
                total_trials_count=excluded.total_trials_count,
                safety_signal_level=excluded.safety_signal_level,
                data_source_mode=excluded.data_source_mode,
                last_synced_at=excluded.last_synced_at
            """,
            {
                "brand_name": brand,
                "generic_name": record.get("generic_name", ""),
                "therapeutic_area": record.get("therapeutic_area", "General"),
                "manufacturer": record.get("manufacturer", "GSK"),
                "fda_application_no": record.get("fda_application_no", ""),
                "boxed_warning": record.get("boxed_warning", ""),
                "warnings_summary": record.get("warnings_summary", ""),
                "contraindications": record.get("contraindications", ""),
                "adverse_reactions_label": record.get("adverse_reactions_label", ""),
                "faers_total_reports": int(record.get("faers_total_reports", 0)),
                "faers_serious_reports": int(record.get("faers_serious_reports", 0)),
                "faers_death_reports": int(record.get("faers_death_reports", 0)),
                "faers_hospitalization_reports": int(record.get("faers_hospitalization_reports", 0)),
                "top_reactions_json": json.dumps(record.get("top_reactions", [])),
                "active_trials_count": int(record.get("active_trials_count", 0)),
                "terminated_trials_count": int(record.get("terminated_trials_count", 0)),
                "total_trials_count": int(record.get("total_trials_count", 0)),
                "safety_signal_level": record.get("safety_signal_level", "Low"),
                "data_source_mode": record.get("data_source_mode", "live"),
                "last_synced_at": record.get("last_synced_at") or _utc_now(),
            },
        )
        row = conn.execute("SELECT id FROM drugs WHERE brand_name = ?", (brand,)).fetchone()
        return int(row["id"])


def replace_drug_trials(drug_id: int, trials: list[dict[str, Any]]) -> None:
    """Replace clinical trial rows for a given drug_id."""
    with get_conn() as conn:
        conn.execute("DELETE FROM trials WHERE drug_id = ?", (drug_id,))
        for t in trials:
            conn.execute(
                """
                INSERT INTO trials (
                    nct_id, drug_id, title, phase, status, sponsor,
                    conditions_json, serious_events_count, other_events_count,
                    deaths_affected, adverse_events_json, url, last_updated
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    t["nct_id"],
                    drug_id,
                    t["title"],
                    t.get("phase", "N/A"),
                    t.get("status", "UNKNOWN"),
                    t.get("sponsor", "GlaxoSmithKline"),
                    json.dumps(t.get("conditions", [])),
                    int(t.get("serious_events_count", 0)),
                    int(t.get("other_events_count", 0)),
                    int(t.get("deaths_affected", 0)),
                    json.dumps(t.get("adverse_events", [])),
                    t.get("url", ""),
                    t.get("last_updated", ""),
                ),
            )


def replace_drug_chunks(drug_id: int, brand_name: str, chunks: list[dict[str, str]]) -> None:
    """Replace vector chunks for a given drug."""
    now = _utc_now()
    with get_conn() as conn:
        conn.execute("DELETE FROM knowledge_chunks WHERE drug_id = ?", (drug_id,))
        for ch in chunks:
            vec = embed_text(f"{ch['title']}\n{ch['content']}")
            conn.execute(
                """
                INSERT INTO knowledge_chunks (
                    drug_id, brand_name, source_type, title, content, embedding, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    drug_id,
                    brand_name.upper(),
                    ch["source_type"],
                    ch["title"],
                    ch["content"],
                    vec.tobytes(),
                    now,
                ),
            )


def _deserialize_drug(row: sqlite3.Row) -> dict[str, Any]:
    d = dict(row)
    d["top_reactions"] = json.loads(d.pop("top_reactions_json", "[]") or "[]")
    total = d["faers_total_reports"] or 0
    d["serious_pct"] = round((d["faers_serious_reports"] / total) * 100, 1) if total else 0.0
    d["death_pct"] = round((d["faers_death_reports"] / total) * 100, 2) if total else 0.0
    d["hospitalization_pct"] = round((d["faers_hospitalization_reports"] / total) * 100, 1) if total else 0.0
    return d


def list_drugs(
    therapeutic_area: str | None = None,
    safety_signal: str | None = None,
    query: str | None = None,
) -> list[dict[str, Any]]:
    """List drugs with optional filters."""
    sql = "SELECT * FROM drugs WHERE 1=1"
    params: list[Any] = []
    if therapeutic_area and therapeutic_area != "All":
        sql += " AND therapeutic_area = ?"
        params.append(therapeutic_area)
    if safety_signal and safety_signal != "All":
        sql += " AND safety_signal_level = ?"
        params.append(safety_signal)
    if query:
        like = f"%{query.strip()}%"
        sql += " AND (brand_name LIKE ? OR generic_name LIKE ? OR boxed_warning LIKE ?)"
        params.extend([like, like, like])
    sql += " ORDER BY faers_total_reports DESC, brand_name ASC"

    with get_conn() as conn:
        rows = conn.execute(sql, params).fetchall()
    return [_deserialize_drug(r) for r in rows]


def get_drug_detail(drug_id: int) -> dict[str, Any] | None:
    """Fetch a single drug along with its linked clinical trials."""
    with get_conn() as conn:
        row = conn.execute("SELECT * FROM drugs WHERE id = ?", (drug_id,)).fetchone()
        if not row:
            return None
        trial_rows = conn.execute(
            "SELECT * FROM trials WHERE drug_id = ? ORDER BY serious_events_count DESC, nct_id DESC",
            (drug_id,),
        ).fetchall()

    drug = _deserialize_drug(row)
    trials = []
    for tr in trial_rows:
        t = dict(tr)
        t["conditions"] = json.loads(t.pop("conditions_json", "[]") or "[]")
        t["adverse_events"] = json.loads(t.pop("adverse_events_json", "[]") or "[]")
        trials.append(t)
    drug["trials"] = trials
    return drug


def search_knowledge_chunks(
    query: str,
    drug_id: int | None = None,
    top_k: int = 5,
) -> list[dict[str, Any]]:
    """Retrieve top-K safety chunks using numpy cosine similarity + exact drug boost."""
    q_vec = embed_text(query)
    q_tokens = set(_TOKEN_RE.findall(query.lower()))

    with get_conn() as conn:
        if drug_id is not None:
            rows = conn.execute(
                "SELECT id, drug_id, brand_name, source_type, title, content, embedding FROM knowledge_chunks WHERE drug_id = ?",
                (drug_id,),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT id, drug_id, brand_name, source_type, title, content, embedding FROM knowledge_chunks"
            ).fetchall()

    if not rows:
        return []

    scored: list[tuple[float, dict[str, Any]]] = []
    for r in rows:
        emb = np.frombuffer(r["embedding"], dtype=np.float32)
        cos = float(np.dot(q_vec, emb)) if emb.size == VECTOR_DIM else 0.0
        brand_boost = 0.35 if r["brand_name"].lower() in q_tokens else 0.0
        title_tokens = set(_TOKEN_RE.findall(r["title"].lower()))
        lexical_overlap = 0.08 * len(q_tokens & title_tokens)
        score = cos + brand_boost + lexical_overlap
        scored.append(
            (
                score,
                {
                    "id": r["id"],
                    "drug_id": r["drug_id"],
                    "brand_name": r["brand_name"],
                    "source_type": r["source_type"],
                    "title": r["title"],
                    "content": r["content"],
                    "score": round(score, 4),
                },
            )
        )

    scored.sort(key=lambda item: item[0], reverse=True)
    return [item[1] for item in scored[:top_k]]
