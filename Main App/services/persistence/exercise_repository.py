import sqlite3
import streamlit as st
from pathlib import Path

_DB_PATH = str(Path(__file__).parent.parent.parent / "data.db")


@st.cache_resource
def _get_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(_DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    conn = _get_connection()

    with conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id         INTEGER PRIMARY KEY AUTOINCREMENT,
                username   TEXT UNIQUE NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS workout_sessions (
                session_id        TEXT PRIMARY KEY,
                user_id           INTEGER REFERENCES users(id),
                start_time        TIMESTAMP NOT NULL,
                end_time          TIMESTAMP,
                duration          REAL DEFAULT 0.0,
                status            TEXT NOT NULL DEFAULT 'ACTIVE',
                total_exercises   INTEGER DEFAULT 0,
                total_repetitions INTEGER DEFAULT 0,
                created_at        TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS exercises (
                id            INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id       INTEGER NOT NULL REFERENCES users(id),
                exercise_name TEXT    NOT NULL,
                reps          INTEGER NOT NULL DEFAULT 0,
                sets          INTEGER NOT NULL DEFAULT 0,
                time          INTEGER NOT NULL DEFAULT 0,
                session_id    TEXT REFERENCES workout_sessions(session_id),
                created_at    TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )

        # Migration helper: ensure session_id column exists if table was created previously
        cursor = conn.execute("PRAGMA table_info(exercises)")
        columns = [row[1] for row in cursor.fetchall()]
        if "session_id" not in columns:
            conn.execute("ALTER TABLE exercises ADD COLUMN session_id TEXT REFERENCES workout_sessions(session_id)")

    from services.persistence.movement_repository import init_movement_table
    init_movement_table()

    from services.persistence.fatigue_repository import init_fatigue_table
    init_fatigue_table()

    from services.persistence.adaptive_repository import init_adaptive_table
    init_adaptive_table()

    from services.persistence.movement_replay_repository import init_replay_table
    init_replay_table()


def get_user(username: str) -> sqlite3.Row:
    conn = _get_connection()

    return conn.execute(
        "SELECT * FROM users WHERE username = ?", (username,)
    ).fetchone()


def create_user(username: str) -> sqlite3.Row:
    conn = _get_connection()
    
    with conn:
        conn.execute(
            "INSERT INTO users (username) VALUES (?)", (username,)
        )

    return get_user(username) 


def get_or_create_user(username: str) -> sqlite3.Row:
    user = get_user(username)

    if user is None:
        user = create_user(username)
    
    return user


def add_exercise(user_id, exercise_name, reps, sets, time, session_id=None):
    conn = _get_connection()

    with conn:
        if session_id:
            existing = conn.execute("""
                SELECT * FROM exercises 
                WHERE user_id = ? AND exercise_name = ? AND session_id = ?
            """, (user_id, exercise_name, session_id)).fetchone()
        else:
            existing = conn.execute("""
                SELECT * FROM exercises 
                WHERE user_id = ? AND exercise_name = ? AND Date(created_at) = Date('now') AND session_id IS NULL
            """, (user_id, exercise_name)).fetchone()

        if existing:
            conn.execute("""
                UPDATE exercises 
                SET reps = reps + ?, sets = sets + ?, time = time + ?
                WHERE id = ?
            """, (reps, sets, time, existing['id']))
        else:
            conn.execute("""
                INSERT INTO exercises (user_id, exercise_name, sets, reps, time, session_id)
                VALUES (?, ?, ?, ?, ?, ?)
            """, (user_id, exercise_name, sets, reps, time, session_id))


def get_users_exercises(user_id):
    conn = _get_connection()

    return conn.execute("""
        SELECT * FROM exercises 
        WHERE user_id = ?
    """, (user_id,)).fetchall()


# Re-export session repository functions for convenience
from services.persistence.session_repository import (
    create_workout_session,
    get_workout_session,
    get_active_session,
    end_workout_session,
    get_user_workout_sessions,
)

