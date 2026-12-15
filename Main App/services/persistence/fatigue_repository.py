import sqlite3
from typing import Optional, Dict, Any, List
from services.persistence.exercise_repository import _get_connection


def init_fatigue_table() -> None:
    """Initializes the fatigue_session_summary table and indexes."""
    conn = _get_connection()
    with conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS fatigue_session_summary (
                id                     INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id             TEXT NOT NULL UNIQUE REFERENCES workout_sessions(session_id),
                user_id                INTEGER NOT NULL REFERENCES users(id),
                exercise               TEXT NOT NULL,
                score                  INTEGER NOT NULL,
                classification         TEXT NOT NULL,
                rom_change_pct         REAL DEFAULT 0.0,
                duration_change_pct    REAL DEFAULT 0.0,
                variability_change_pct REAL DEFAULT 0.0,
                symmetry_change_deg    REAL DEFAULT 0.0,
                reps_analyzed          INTEGER NOT NULL,
                coaching_message       TEXT,
                created_at             TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_fatigue_user_exercise 
            ON fatigue_session_summary(user_id, exercise)
        """)


def save_fatigue_summary(
    session_id: str,
    user_id: int,
    exercise: str,
    score: int,
    classification: str,
    rom_change_pct: float,
    duration_change_pct: float,
    variability_change_pct: float,
    symmetry_change_deg: float,
    reps_analyzed: int,
    coaching_message: str = ""
) -> None:
    """Inserts or updates the final fatigue summary for a workout session."""
    conn = _get_connection()
    with conn:
        conn.execute("""
            INSERT INTO fatigue_session_summary (
                session_id, user_id, exercise, score, classification,
                rom_change_pct, duration_change_pct, variability_change_pct,
                symmetry_change_deg, reps_analyzed, coaching_message
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(session_id) DO UPDATE SET
                score = excluded.score,
                classification = excluded.classification,
                rom_change_pct = excluded.rom_change_pct,
                duration_change_pct = excluded.duration_change_pct,
                variability_change_pct = excluded.variability_change_pct,
                symmetry_change_deg = excluded.symmetry_change_deg,
                reps_analyzed = excluded.reps_analyzed,
                coaching_message = excluded.coaching_message
        """, (
            session_id,
            user_id,
            exercise,
            int(score),
            classification,
            round(float(rom_change_pct), 1),
            round(float(duration_change_pct), 1),
            round(float(variability_change_pct), 1),
            round(float(symmetry_change_deg), 1),
            int(reps_analyzed),
            coaching_message
        ))


def get_session_fatigue_summary(session_id: str) -> Optional[sqlite3.Row]:
    """Retrieves the stored fatigue summary for a specific session."""
    conn = _get_connection()
    return conn.execute(
        "SELECT * FROM fatigue_session_summary WHERE session_id = ?",
        (session_id,)
    ).fetchone()


def get_user_fatigue_history(user_id: int, exercise: Optional[str] = None) -> List[sqlite3.Row]:
    """Retrieves historical fatigue summaries for a user."""
    conn = _get_connection()
    query = "SELECT * FROM fatigue_session_summary WHERE user_id = ?"
    params: List[Any] = [user_id]
    if exercise:
        query += " AND exercise = ?"
        params.append(exercise)
    query += " ORDER BY created_at DESC"
    return conn.execute(query, params).fetchall()
