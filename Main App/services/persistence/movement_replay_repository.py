import sqlite3
from typing import Optional, Dict, Any, List
from services.persistence.exercise_repository import _get_connection


def init_replay_table() -> None:
    """Initializes the rep_movement_trajectories table and indexes."""
    conn = _get_connection()
    with conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS rep_movement_trajectories (
                id               INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id          INTEGER NOT NULL REFERENCES users(id),
                session_id       TEXT NOT NULL REFERENCES workout_sessions(session_id),
                exercise         TEXT NOT NULL,
                rep_index        INTEGER NOT NULL,
                phase_pct        INTEGER NOT NULL,
                primary_angle    REAL NOT NULL,
                secondary_angle  REAL,
                left_angle       REAL,
                right_angle      REAL,
                status_note      TEXT,
                created_at       TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_rep_trajectory_lookup 
            ON rep_movement_trajectories(session_id, exercise, rep_index)
        """)
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_rep_trajectory_user 
            ON rep_movement_trajectories(user_id, exercise)
        """)


def record_rep_trajectory(
    user_id: int,
    session_id: str,
    exercise: str,
    rep_index: int,
    phase_points: List[Dict[str, Any]]
) -> None:
    """
    Inserts normalized movement phase points for a completed repetition.
    phase_points should contain dicts with:
        phase_pct (int: 0, 25, 50, 75, 100),
        primary_angle (float),
        secondary_angle (Optional[float]),
        left_angle (Optional[float]),
        right_angle (Optional[float]),
        status_note (Optional[str])
    """
    if not phase_points:
        return

    conn = _get_connection()
    rows = [
        (
            user_id,
            session_id,
            exercise,
            int(rep_index),
            int(p["phase_pct"]),
            round(float(p["primary_angle"]), 1),
            round(float(p["secondary_angle"]), 1) if p.get("secondary_angle") is not None else None,
            round(float(p["left_angle"]), 1) if p.get("left_angle") is not None else None,
            round(float(p["right_angle"]), 1) if p.get("right_angle") is not None else None,
            p.get("status_note", "")
        )
        for p in phase_points
    ]

    with conn:
        conn.executemany("""
            INSERT INTO rep_movement_trajectories (
                user_id, session_id, exercise, rep_index, phase_pct,
                primary_angle, secondary_angle, left_angle, right_angle, status_note
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, rows)


def get_rep_trajectory(
    session_id: str,
    exercise: str,
    rep_index: int
) -> List[sqlite3.Row]:
    """Retrieves all phase points for a specific repetition ordered by phase percentage."""
    conn = _get_connection()
    return conn.execute("""
        SELECT phase_pct, primary_angle, secondary_angle, left_angle, right_angle, status_note, created_at
        FROM rep_movement_trajectories
        WHERE session_id = ? AND exercise = ? AND rep_index = ?
        ORDER BY phase_pct ASC
    """, (session_id, exercise, rep_index)).fetchall()


def get_session_reps_list(session_id: str, exercise: str) -> List[int]:
    """Retrieves all distinct repetition indices recorded for a session and exercise."""
    conn = _get_connection()
    # Check rep_movement_trajectories first
    rows = conn.execute("""
        SELECT DISTINCT rep_index 
        FROM rep_movement_trajectories
        WHERE session_id = ? AND exercise = ?
        ORDER BY rep_index ASC
    """, (session_id, exercise)).fetchall()

    if rows:
        return [r["rep_index"] for r in rows if r["rep_index"] > 0]

    # Fallback to movement_measurements if older session
    rows = conn.execute("""
        SELECT DISTINCT rep_index
        FROM movement_measurements
        WHERE session_id = ? AND exercise = ?
        ORDER BY rep_index ASC
    """, (session_id, exercise)).fetchall()

    return [r["rep_index"] for r in rows if r["rep_index"] > 0]


def get_early_rep_trajectory(
    session_id: str,
    exercise: str,
    preferred_rep: int = 1
) -> List[sqlite3.Row]:
    """Retrieves an early reference rep trajectory from the same session."""
    conn = _get_connection()
    rows = get_rep_trajectory(session_id, exercise, preferred_rep)
    if rows:
        return rows

    # Try rep 2 if rep 1 is missing
    return get_rep_trajectory(session_id, exercise, preferred_rep + 1)
