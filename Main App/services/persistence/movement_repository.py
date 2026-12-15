import sqlite3
from typing import Optional, List, Dict, Any
from services.persistence.exercise_repository import _get_connection


def init_movement_table() -> None:
    """Initializes the movement_measurements table and indexes."""
    conn = _get_connection()
    with conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS movement_measurements (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id     INTEGER NOT NULL REFERENCES users(id),
                session_id  TEXT NOT NULL REFERENCES workout_sessions(session_id),
                exercise    TEXT NOT NULL,
                metric      TEXT NOT NULL,
                value       REAL NOT NULL,
                rep_index   INTEGER DEFAULT 0,
                left_val    REAL,
                right_val   REAL,
                created_at  TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_movement_user_exercise 
            ON movement_measurements(user_id, exercise, metric)
        """)
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_movement_session 
            ON movement_measurements(session_id)
        """)

        # Migration helper: ensure left_val and right_val exist if table already existed
        cursor = conn.execute("PRAGMA table_info(movement_measurements)")
        existing_cols = [row[1] for row in cursor.fetchall()]
        if "left_val" not in existing_cols:
            conn.execute("ALTER TABLE movement_measurements ADD COLUMN left_val REAL")
        if "right_val" not in existing_cols:
            conn.execute("ALTER TABLE movement_measurements ADD COLUMN right_val REAL")


def record_measurement(
    user_id: int,
    session_id: str,
    exercise: str,
    metric: str,
    value: float,
    rep_index: int = 0
) -> None:
    """Records a single movement measurement observation."""
    conn = _get_connection()
    with conn:
        conn.execute("""
            INSERT INTO movement_measurements (
                user_id, session_id, exercise, metric, value, rep_index
            ) VALUES (?, ?, ?, ?, ?, ?)
        """, (user_id, session_id, exercise, metric, round(float(value), 2), int(rep_index)))


def record_measurements_batch(
    measurements: List[Dict[str, Any]]
) -> None:
    """Bulk records a list of movement and symmetry measurements."""
    if not measurements:
        return
    conn = _get_connection()
    rows = [
        (
            m["user_id"],
            m["session_id"],
            m["exercise"],
            m["metric"],
            round(float(m["value"]), 2),
            int(m.get("rep_index", 0)),
            round(float(m["left_val"]), 2) if m.get("left_val") is not None else None,
            round(float(m["right_val"]), 2) if m.get("right_val") is not None else None
        )
        for m in measurements
    ]
    with conn:
        conn.executemany("""
            INSERT INTO movement_measurements (
                user_id, session_id, exercise, metric, value, rep_index, left_val, right_val
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, rows)


def get_historical_measurements(
    user_id: int,
    exercise: str,
    metric: Optional[str] = None,
    exclude_session_id: Optional[str] = None
) -> List[sqlite3.Row]:
    """
    Fetches historical measurements for a given user and exercise.
    Optionally filters by metric and excludes the current active session.
    """
    conn = _get_connection()
    query = """
        SELECT metric, value, rep_index, created_at, session_id 
        FROM movement_measurements
        WHERE user_id = ? AND exercise = ?
    """
    params: List[Any] = [user_id, exercise]

    if metric:
        query += " AND metric = ?"
        params.append(metric)

    if exclude_session_id:
        query += " AND session_id != ?"
        params.append(exclude_session_id)

    query += " ORDER BY created_at ASC"
    return conn.execute(query, params).fetchall()


def get_session_measurements(
    session_id: str,
    exercise: Optional[str] = None
) -> List[sqlite3.Row]:
    """Retrieves all measurements recorded for a specific workout session."""
    conn = _get_connection()
    query = """
        SELECT exercise, metric, value, rep_index, created_at 
        FROM movement_measurements
        WHERE session_id = ?
    """
    params: List[Any] = [session_id]

    if exercise:
        query += " AND exercise = ?"
        params.append(exercise)

    query += " ORDER BY id ASC"
    return conn.execute(query, params).fetchall()


def get_session_symmetry(
    session_id: str,
    exercise: Optional[str] = None
) -> List[sqlite3.Row]:
    """
    Retrieves all bilateral symmetry observations for a workout session.
    Filters specifically for rows where left_val and right_val are recorded.
    """
    conn = _get_connection()
    query = """
        SELECT id, user_id, session_id, exercise, metric, value, rep_index, left_val, right_val, created_at 
        FROM movement_measurements
        WHERE session_id = ? AND left_val IS NOT NULL AND right_val IS NOT NULL
    """
    params: List[Any] = [session_id]

    if exercise:
        query += " AND exercise = ?"
        params.append(exercise)

    query += " ORDER BY rep_index ASC, id ASC"
    return conn.execute(query, params).fetchall()


def get_historical_symmetry(
    user_id: int,
    exercise: str,
    metric: Optional[str] = None,
    exclude_session_id: Optional[str] = None
) -> List[sqlite3.Row]:
    """
    Retrieves historical bilateral symmetry observations for a user and exercise.
    Optionally excludes an active session.
    """
    conn = _get_connection()
    query = """
        SELECT id, user_id, session_id, exercise, metric, value, rep_index, left_val, right_val, created_at 
        FROM movement_measurements
        WHERE user_id = ? AND exercise = ? AND left_val IS NOT NULL AND right_val IS NOT NULL
    """
    params: List[Any] = [user_id, exercise]

    if metric:
        query += " AND metric = ?"
        params.append(metric)

    if exclude_session_id:
        query += " AND session_id != ?"
        params.append(exclude_session_id)

    query += " ORDER BY created_at ASC"
    return conn.execute(query, params).fetchall()

