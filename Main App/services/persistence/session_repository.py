import sqlite3
import uuid
from datetime import datetime
from typing import Optional, List
from services.persistence.exercise_repository import _get_connection


def create_workout_session(
    user_id: Optional[int] = None,
    session_id: Optional[str] = None,
    start_time: Optional[str] = None
) -> str:
    """
    Creates a new workout session record with status ACTIVE.
    Automatically marks any prior dangling ACTIVE sessions for this user as COMPLETED.
    """
    conn = _get_connection()

    if session_id is None:
        session_id = str(uuid.uuid4())

    if start_time is None:
        start_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # If user has any previously unfinished ACTIVE sessions, finalize them consistently
    # via end_workout_session() before opening the new transaction/session.
    if user_id:
        dangling_sessions = conn.execute(
            "SELECT session_id FROM workout_sessions WHERE user_id = ? AND status = 'ACTIVE'",
            (user_id,)
        ).fetchall()
        for row in dangling_sessions:
            end_workout_session(session_id=row["session_id"], end_time=start_time)

    with conn:
        conn.execute("""
            INSERT INTO workout_sessions (
                session_id, user_id, start_time, end_time, duration, status, total_exercises, total_repetitions
            ) VALUES (?, ?, ?, NULL, 0.0, 'ACTIVE', 0, 0)
        """, (session_id, user_id, start_time))

    return session_id


def get_workout_session(session_id: str) -> Optional[sqlite3.Row]:
    """Retrieves a workout session by its unique session ID."""
    conn = _get_connection()
    return conn.execute(
        "SELECT * FROM workout_sessions WHERE session_id = ?", (session_id,)
    ).fetchone()


def get_active_session(user_id: Optional[int] = None) -> Optional[sqlite3.Row]:
    """Retrieves the latest active session for a given user or globally."""
    conn = _get_connection()
    if user_id:
        return conn.execute(
            """
            SELECT * FROM workout_sessions 
            WHERE user_id = ? AND status = 'ACTIVE' 
            ORDER BY start_time DESC LIMIT 1
            """,
            (user_id,)
        ).fetchone()
    
    return conn.execute(
        "SELECT * FROM workout_sessions WHERE status = 'ACTIVE' ORDER BY start_time DESC LIMIT 1"
    ).fetchone()


def end_workout_session(
    session_id: str,
    end_time: Optional[str] = None,
    total_exercises: Optional[int] = None,
    total_repetitions: Optional[int] = None
) -> Optional[sqlite3.Row]:
    """
    Finalizes an active workout session:
    - Sets end_time
    - Computes duration from start_time
    - Calculates total_exercises and total_repetitions from associated exercise records if not explicitly passed
    - Changes status to COMPLETED
    """
    conn = _get_connection()

    session = conn.execute(
        "SELECT * FROM workout_sessions WHERE session_id = ?", (session_id,)
    ).fetchone()

    if not session:
        return None

    if end_time is None:
        end_time_dt = datetime.now()
        end_time_str = end_time_dt.strftime("%Y-%m-%d %H:%M:%S")
    else:
        end_time_str = end_time
        try:
            end_time_dt = datetime.strptime(end_time, "%Y-%m-%d %H:%M:%S")
        except ValueError:
            end_time_dt = datetime.now()

    # Calculate duration
    start_time_str = session["start_time"]
    try:
        start_time_dt = datetime.strptime(start_time_str, "%Y-%m-%d %H:%M:%S")
        duration = max(0.0, round((end_time_dt - start_time_dt).total_seconds(), 2))
    except Exception:
        duration = 0.0

    # Calculate total exercises and total repetitions from existing exercise records if not supplied
    if total_exercises is None or total_repetitions is None:
        stats = conn.execute("""
            SELECT 
                COUNT(DISTINCT exercise_name) AS total_ex,
                COALESCE(SUM(reps), 0) AS total_reps
            FROM exercises
            WHERE session_id = ?
        """, (session_id,)).fetchone()

        computed_ex = stats["total_ex"] if stats else 0
        computed_reps = stats["total_reps"] if stats else 0

        if total_exercises is None:
            total_exercises = computed_ex
        if total_repetitions is None:
            total_repetitions = computed_reps

    with conn:
        conn.execute("""
            UPDATE workout_sessions
            SET end_time = ?,
                duration = ?,
                status = 'COMPLETED',
                total_exercises = ?,
                total_repetitions = ?
            WHERE session_id = ?
        """, (end_time_str, duration, total_exercises, total_repetitions, session_id))

    return conn.execute(
        "SELECT * FROM workout_sessions WHERE session_id = ?", (session_id,)
    ).fetchone()


def get_user_workout_sessions(user_id: int) -> List[sqlite3.Row]:
    """Returns all workout sessions for a given user ordered from newest to oldest."""
    conn = _get_connection()
    return conn.execute(
        "SELECT * FROM workout_sessions WHERE user_id = ? ORDER BY start_time DESC",
        (user_id,)
    ).fetchall()
