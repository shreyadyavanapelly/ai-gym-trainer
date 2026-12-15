import sqlite3
from typing import Optional, Dict, Any, List
from services.persistence.exercise_repository import _get_connection


def init_adaptive_table() -> None:
    """Initializes the adaptive_recommendations table and indexes."""
    conn = _get_connection()
    with conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS adaptive_recommendations (
                id                 INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id            INTEGER NOT NULL REFERENCES users(id),
                exercise           TEXT NOT NULL,
                session_id         TEXT REFERENCES workout_sessions(session_id),
                recommendation     TEXT NOT NULL,
                readiness_score    INTEGER NOT NULL,
                performance_trend  TEXT NOT NULL,
                current_sets       INTEGER NOT NULL,
                current_reps       INTEGER NOT NULL,
                recommended_sets   INTEGER NOT NULL,
                recommended_reps   INTEGER NOT NULL,
                reason             TEXT,
                created_at         TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_adaptive_user_exercise 
            ON adaptive_recommendations(user_id, exercise)
        """)
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_adaptive_created_at 
            ON adaptive_recommendations(created_at)
        """)


def save_adaptive_recommendation(
    user_id: int,
    exercise: str,
    recommendation: str,
    readiness_score: int,
    performance_trend: str,
    current_sets: int,
    current_reps: int,
    recommended_sets: int,
    recommended_reps: int,
    reason: str,
    session_id: Optional[str] = None
) -> int:
    """Persists a workout adaptation recommendation."""
    conn = _get_connection()
    with conn:
        cursor = conn.execute("""
            INSERT INTO adaptive_recommendations (
                user_id, exercise, session_id, recommendation, readiness_score,
                performance_trend, current_sets, current_reps,
                recommended_sets, recommended_reps, reason
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            user_id,
            exercise,
            session_id,
            recommendation,
            int(readiness_score),
            performance_trend,
            int(current_sets),
            int(current_reps),
            int(recommended_sets),
            int(recommended_reps),
            reason
        ))
        return cursor.lastrowid


def get_latest_recommendation(user_id: int, exercise: str) -> Optional[sqlite3.Row]:
    """Retrieves the latest adaptation recommendation for a user and exercise."""
    conn = _get_connection()
    return conn.execute("""
        SELECT * FROM adaptive_recommendations 
        WHERE user_id = ? AND exercise = ?
        ORDER BY created_at DESC LIMIT 1
    """, (user_id, exercise)).fetchone()


def get_recommendation_history(user_id: int, exercise: Optional[str] = None) -> List[sqlite3.Row]:
    """Retrieves adaptation recommendation history for a user."""
    conn = _get_connection()
    query = "SELECT * FROM adaptive_recommendations WHERE user_id = ?"
    params: List[Any] = [user_id]
    if exercise:
        query += " AND exercise = ?"
        params.append(exercise)
    query += " ORDER BY created_at DESC LIMIT 50"
    return conn.execute(query, params).fetchall()
