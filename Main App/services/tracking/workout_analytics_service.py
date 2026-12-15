import sqlite3
import statistics
from datetime import datetime, date, timedelta
from typing import Dict, Any, List, Optional, Tuple

from services.persistence.exercise_repository import _get_connection
from services.persistence.session_repository import get_active_session, get_user_workout_sessions
from services.tracking.movement_fingerprint import get_exercise_movement_fingerprint
from services.tracking.symmetry_service import is_symmetry_supported


# Primary metric mapping per exercise
EXERCISE_PRIMARY_METRIC: Dict[str, Dict[str, Any]] = {
    "Squats": {
        "metric": "knee_angle",
        "label": "Knee Angle (Squat Depth)",
        "unit": "°",
        "is_smaller_better_rom": True,
    },
    "Push-ups": {
        "metric": "elbow_angle",
        "label": "Elbow Angle (Push-up Depth)",
        "unit": "°",
        "is_smaller_better_rom": True,
    },
    "Biceps Curls (Dumbbell)": {
        "metric": "elbow_angle",
        "label": "Elbow Angle (Curl Flexion)",
        "unit": "°",
        "is_smaller_better_rom": True,
    },
    "Shoulder Press": {
        "metric": "elbow_angle",
        "label": "Elbow Angle (Overhead Lockout)",
        "unit": "°",
        "is_smaller_better_rom": False,
    },
    "Lunges": {
        "metric": "front_knee_angle",
        "label": "Front Knee Angle (Lunge Depth)",
        "unit": "°",
        "is_smaller_better_rom": True,
    },
}


def _get_completed_session_index_map(user_id: int) -> Dict[str, int]:
    """
    Maps each COMPLETED workout session_id for a user to a stable, chronological
    1-based session number so labels stay consistent across all analytics tabs.
    """
    conn = _get_connection()
    rows = conn.execute("""
        SELECT session_id
        FROM workout_sessions
        WHERE user_id = ? AND status = 'COMPLETED'
        ORDER BY start_time ASC, rowid ASC
    """, (user_id,)).fetchall()
    return {r["session_id"]: idx for idx, r in enumerate(rows, 1)}


# ==============================================================================
# 1. OVERVIEW & CONSISTENCY
# ==============================================================================

def calculate_workout_streak(sessions: List[sqlite3.Row]) -> int:
    """Calculates consecutive calendar day workout streak from completed sessions."""
    if not sessions:
        return 0

    session_dates = set()
    for s in sessions:
        if s["status"] == "COMPLETED" and s["start_time"]:
            try:
                d_str = str(s["start_time"])[:10]
                session_dates.add(datetime.strptime(d_str, "%Y-%m-%d").date())
            except Exception:
                pass

    if not session_dates:
        return 0

    sorted_dates = sorted(list(session_dates), reverse=True)
    today = date.today()

    # If the latest workout was older than yesterday, streak is inactive (0)
    if sorted_dates[0] < today - timedelta(days=1):
        return 0

    streak = 1
    current = sorted_dates[0]
    for prev in sorted_dates[1:]:
        if current - prev == timedelta(days=1):
            streak += 1
            current = prev
        elif current == prev:
            continue
        else:
            break

    return streak


def get_user_workout_overview(user_id: int) -> Dict[str, Any]:
    """Computes high-level workout summary statistics from COMPLETED sessions."""
    sessions = get_user_workout_sessions(user_id)
    completed_sessions = [s for s in sessions if s["status"] == "COMPLETED"]

    conn = _get_connection()
    exercises = conn.execute("""
        SELECT e.*
        FROM exercises e
        INNER JOIN workout_sessions w ON e.session_id = w.session_id
        WHERE e.user_id = ? AND w.status = 'COMPLETED'
    """, (user_id,)).fetchall()

    total_completed = len(completed_sessions)
    total_reps = sum(e["reps"] for e in exercises)
    total_sets = sum(e["sets"] for e in exercises)
    total_time_sec = sum(s["duration"] for s in completed_sessions if s["duration"])

    # Most frequent exercise
    exercise_counts: Dict[str, int] = {}
    for e in exercises:
        name = e["exercise_name"]
        exercise_counts[name] = exercise_counts.get(name, 0) + e["reps"]

    most_frequent = "N/A"
    if exercise_counts:
        most_frequent = max(exercise_counts.items(), key=lambda x: x[1])[0]

    # Latest workout date
    latest_date = "N/A"
    if completed_sessions and completed_sessions[0]["start_time"]:
        latest_date = str(completed_sessions[0]["start_time"])[:10]

    # Format duration
    mins = int(total_time_sec // 60)
    secs = int(total_time_sec % 60)
    duration_str = f"{mins}m {secs}s" if mins > 0 else f"{secs}s"

    streak = calculate_workout_streak(sessions)

    return {
        "has_data": total_completed > 0,
        "total_completed_workouts": total_completed,
        "total_exercises_logged": len(exercises),
        "total_repetitions": total_reps,
        "total_sets": total_sets,
        "total_workout_time_sec": total_time_sec,
        "total_workout_time_display": duration_str,
        "most_frequent_exercise": most_frequent,
        "latest_workout_date": latest_date,
        "current_streak_days": streak,
    }


def get_consistency_metrics(user_id: int) -> Dict[str, Any]:
    """Computes workout frequency, duration averages, and consistency score."""
    sessions = get_user_workout_sessions(user_id)
    completed = [s for s in sessions if s["status"] == "COMPLETED"]
    count = len(completed)

    if count == 0:
        return {
            "has_data": False,
            "total_sessions": 0,
            "avg_duration_min": 0.0,
            "consistency_rating": "Collecting data",
            "frequency_desc": "No completed sessions yet"
        }

    durations = [s["duration"] for s in completed if s["duration"] and s["duration"] > 0]
    avg_dur_min = round((statistics.mean(durations) / 60.0), 1) if durations else 0.0

    # Calculate date span for weekly frequency
    try:
        first_d = datetime.strptime(str(completed[-1]["start_time"])[:10], "%Y-%m-%d").date()
        last_d = datetime.strptime(str(completed[0]["start_time"])[:10], "%Y-%m-%d").date()
        weeks = max(1.0, (last_d - first_d).days / 7.0)
        weekly_rate = round(count / weeks, 1)
    except Exception:
        weekly_rate = float(count)

    streak = calculate_workout_streak(sessions)

    if count >= 4 and weekly_rate >= 2.5:
        rating = "High Consistency"
    elif count >= 2:
        rating = "Moderate Consistency"
    else:
        rating = "Developing Consistency"

    return {
        "has_data": True,
        "total_sessions": count,
        "avg_duration_min": avg_dur_min,
        "weekly_rate": weekly_rate,
        "streak_days": streak,
        "consistency_rating": rating,
        "frequency_desc": f"{weekly_rate} workouts / week (avg {avg_dur_min} mins/session)"
    }


# ==============================================================================
# 2. VOLUME PROGRESSION
# ==============================================================================

def get_exercise_volume_trend(user_id: int, exercise: str) -> Dict[str, Any]:
    """
    Extracts session-by-session volume (reps, sets, duration) for a specific exercise
    across COMPLETED workout sessions.
    Computes volume change percentage and trend direction.
    """
    conn = _get_connection()
    rows = conn.execute("""
        SELECT 
            e.reps, e.sets, e.time, e.session_id, e.created_at,
            w.start_time, w.duration AS session_duration
        FROM exercises e
        INNER JOIN workout_sessions w ON e.session_id = w.session_id
        WHERE e.user_id = ? AND e.exercise_name = ? AND w.status = 'COMPLETED'
        ORDER BY w.start_time ASC, e.id ASC
    """, (user_id, exercise)).fetchall()

    if not rows:
        return {
            "has_data": False,
            "exercise": exercise,
            "session_count": 0,
            "points": [],
            "trend": "Insufficient data",
            "summary": f"No completed workout volume recorded for {exercise} yet."
        }

    session_index_map = _get_completed_session_index_map(user_id)
    points = []
    for idx, r in enumerate(rows, 1):
        sess_num = session_index_map.get(r["session_id"], idx)
        dt_label = str(r["start_time"] or r["created_at"])[:10]
        points.append({
            "session_num": sess_num,
            "date": dt_label,
            "session_label": f"Session {sess_num} ({dt_label})",
            "reps": int(r["reps"]),
            "sets": int(r["sets"]),
            "duration_sec": int(r["time"] or r["session_duration"] or 0)
        })

    session_count = len(points)
    if session_count < 2:
        trend = "Insufficient data"
        pct_change = 0.0
        summary = f"Completed 1 session with {points[0]['reps']} reps. Need ≥ 2 sessions for volume trend."
    else:
        early_vol = points[0]["reps"]
        latest_vol = points[-1]["reps"]
        pct_change = round(((latest_vol - early_vol) / max(1, early_vol)) * 100.0, 1)

        if pct_change >= 10.0:
            trend = "Increasing ↗"
            summary = f"Total volume increased by {pct_change}% (from {early_vol} to {latest_vol} reps)."
        elif pct_change <= -10.0:
            trend = "Decreasing ↘"
            summary = f"Total volume decreased by {abs(pct_change)}% (from {early_vol} to {latest_vol} reps)."
        else:
            trend = "Stable ↔"
            summary = f"Volume remained steady across sessions ({latest_vol} reps vs {early_vol} reps early)."

    return {
        "has_data": True,
        "exercise": exercise,
        "session_count": session_count,
        "points": points,
        "trend": trend,
        "pct_change": pct_change if session_count >= 2 else 0.0,
        "summary": summary
    }


# ==============================================================================
# 3. MOVEMENT QUALITY PROGRESSION
# ==============================================================================

def get_exercise_movement_quality_trend(user_id: int, exercise: str) -> Dict[str, Any]:
    """
    Analyzes session-level movement quality progression against the user's
    Personal Movement Fingerprint baseline.
    """
    meta = EXERCISE_PRIMARY_METRIC.get(exercise, EXERCISE_PRIMARY_METRIC["Squats"])
    primary_metric = meta["metric"]
    unit = meta["unit"]
    smaller_is_deeper = meta["is_smaller_better_rom"]

    conn = _get_connection()
    # Query rep-level measurements grouped by COMPLETED session
    rows = conn.execute("""
        SELECT m.session_id, AVG(m.value) AS avg_val, COUNT(*) AS rep_count, w.start_time AS date_time
        FROM movement_measurements m
        INNER JOIN workout_sessions w ON m.session_id = w.session_id
        WHERE m.user_id = ? AND m.exercise = ? AND m.metric = ? AND w.status = 'COMPLETED'
        GROUP BY m.session_id
        ORDER BY w.start_time ASC, MIN(m.id) ASC
    """, (user_id, exercise, primary_metric)).fetchall()

    active_sess = get_active_session(user_id)
    active_sess_id = active_sess["session_id"] if active_sess else None
    fp = get_exercise_movement_fingerprint(
        user_id=user_id,
        exercise=exercise,
        active_session_id=active_sess_id
    )
    base_info = fp.get("baselines", {}).get(primary_metric, {})
    has_baseline = base_info.get("has_baseline", False)

    base_mean = float(base_info.get("mean", 0.0))
    base_std = float(base_info.get("std", 1.0))
    lower_bound = round(base_mean - base_std, 1) if has_baseline else 0.0
    upper_bound = round(base_mean + base_std, 1) if has_baseline else 0.0

    if not rows:
        return {
            "has_data": False,
            "exercise": exercise,
            "metric_label": meta["label"],
            "unit": unit,
            "points": [],
            "has_baseline": has_baseline,
            "trend": "Insufficient data",
            "summary": f"No completed movement measurements recorded for {exercise}."
        }

    session_index_map = _get_completed_session_index_map(user_id)
    points = []
    for idx, r in enumerate(rows, 1):
        sess_num = session_index_map.get(r["session_id"], idx)
        dt_label = str(r["date_time"])[:10]
        points.append({
            "session_num": sess_num,
            "date": dt_label,
            "session_label": f"Session {sess_num} ({dt_label})",
            "avg_angle": round(float(r["avg_val"]), 1),
            "rep_count": int(r["rep_count"]),
            "baseline_mean": base_mean if has_baseline else None,
            "baseline_lower": lower_bound if has_baseline else None,
            "baseline_upper": upper_bound if has_baseline else None,
        })

    session_count = len(points)
    if session_count < 2:
        trend = "Insufficient data"
        summary = f"Recorded 1 session (avg {points[0]['avg_angle']}{unit}). Complete more sessions to analyze quality trends."
    else:
        first_avg = points[0]["avg_angle"]
        last_avg = points[-1]["avg_angle"]
        diff = round(last_avg - first_avg, 1)

        # Interpret quality change according to exercise directionality
        if smaller_is_deeper:
            # Squats, Push-ups, Curls, Lunges: smaller angle is deeper
            if diff <= -4.0:
                trend = "Depth Improving ↗"
                summary = f"Movement range expanded: depth reached {last_avg}{unit} ({abs(diff)}{unit} deeper than early sessions)."
            elif diff >= 5.0:
                trend = "Range Compressing ↘"
                summary = f"Movement range shortened: average depth is {last_avg}{unit} (+{diff}{unit} shallower than early sessions)."
            else:
                trend = "Quality Stable & Consistent ↔"
                summary = f"Depth remained highly consistent across sessions ({last_avg}{unit} vs {first_avg}{unit} early)."
        else:
            # Shoulder Press: larger angle is fuller extension
            if diff >= 5.0:
                trend = "Lockout Improving ↗"
                summary = f"Overhead lockout improved by +{diff}{unit} (now averaging {last_avg}{unit})."
            elif diff <= -5.0:
                trend = "Lockout Declining ↘"
                summary = f"Overhead extension declined by {abs(diff)}{unit} (averaging {last_avg}{unit})."
            else:
                trend = "Lockout Stable & Consistent ↔"
                summary = f"Overhead lockout remained consistent across workouts ({last_avg}{unit})."

    return {
        "has_data": True,
        "exercise": exercise,
        "metric_label": meta["label"],
        "unit": unit,
        "session_count": session_count,
        "points": points,
        "has_baseline": has_baseline,
        "baseline_mean": base_mean,
        "baseline_range": base_info.get("display_range", "N/A"),
        "trend": trend,
        "summary": summary
    }


# ==============================================================================
# 4. FATIGUE TREND
# ==============================================================================

def get_fatigue_progression_trend(user_id: int, exercise: str) -> Dict[str, Any]:
    """Analyzes historical fatigue deterioration scores across COMPLETED sessions."""
    conn = _get_connection()
    records = conn.execute("""
        SELECT f.*, w.start_time
        FROM fatigue_session_summary f
        INNER JOIN workout_sessions w ON f.session_id = w.session_id
        WHERE f.user_id = ? AND f.exercise = ? AND w.status = 'COMPLETED'
        ORDER BY w.start_time ASC, f.id ASC
    """, (user_id, exercise)).fetchall()

    if not records:
        return {
            "has_data": False,
            "exercise": exercise,
            "points": [],
            "trend": "Insufficient data",
            "summary": f"No completed fatigue session records stored for {exercise}."
        }

    session_index_map = _get_completed_session_index_map(user_id)
    points = []
    for idx, r in enumerate(records, 1):
        sess_num = session_index_map.get(r["session_id"], idx)
        dt_label = str(r["start_time"] or r["created_at"])[:10]
        points.append({
            "session_num": sess_num,
            "date": dt_label,
            "session_label": f"Session {sess_num} ({dt_label})",
            "score": int(r["score"]),
            "classification": r["classification"],
            "rom_change_pct": float(r["rom_change_pct"]),
            "duration_change_pct": float(r["duration_change_pct"]),
            "reps_analyzed": int(r["reps_analyzed"])
        })

    session_count = len(points)
    if session_count < 2:
        trend = "Insufficient data"
        summary = f"1 session recorded (deterioration score: {points[0]['score']}/100). Need ≥ 2 sessions for fatigue trend."
    else:
        first_score = points[0]["score"]
        last_score = points[-1]["score"]
        score_diff = last_score - first_score

        if score_diff <= -8:
            trend = "Fatigue Resistance Improving ↗"
            summary = f"Form deterioration decreased from {first_score} to {last_score}/100 across sessions."
        elif score_diff >= 10:
            trend = "Deterioration Increasing ↘"
            summary = f"Movement deterioration score rose from {first_score} to {last_score}/100 across sessions."
        else:
            trend = "Fatigue Resistance Stable ↔"
            summary = f"Deterioration resistance remained steady (latest score: {last_score}/100 vs {first_score} early)."

    return {
        "has_data": True,
        "exercise": exercise,
        "session_count": session_count,
        "points": points,
        "trend": trend,
        "summary": summary
    }


# ==============================================================================
# 5. SYMMETRY PROGRESSION
# ==============================================================================

def get_symmetry_progression_trend(user_id: int, exercise: str) -> Dict[str, Any]:
    """Analyzes historical bilateral movement symmetry difference over sessions."""
    sym_supported = is_symmetry_supported(exercise)
    if not sym_supported:
        return {
            "supported": False,
            "exercise": exercise,
            "reason": f"{exercise} is a unilateral movement; bilateral symmetry is not applicable.",
            "points": [],
            "trend": "N/A (Unilateral)"
        }

    conn = _get_connection()
    rows = conn.execute("""
        SELECT m.session_id, AVG(m.value) AS avg_diff, AVG(m.left_val) AS avg_left, AVG(m.right_val) AS avg_right,
               COUNT(*) AS rep_count, w.start_time AS date_time
        FROM movement_measurements m
        INNER JOIN workout_sessions w ON m.session_id = w.session_id
        WHERE m.user_id = ? AND m.exercise = ?
          AND m.left_val IS NOT NULL AND m.right_val IS NOT NULL
          AND w.status = 'COMPLETED'
        GROUP BY m.session_id
        ORDER BY w.start_time ASC, MIN(m.id) ASC
    """, (user_id, exercise)).fetchall()

    if not rows:
        return {
            "supported": True,
            "has_data": False,
            "exercise": exercise,
            "points": [],
            "trend": "Insufficient data",
            "summary": f"No completed bilateral symmetry observations recorded yet for {exercise}."
        }

    session_index_map = _get_completed_session_index_map(user_id)
    points = []
    for idx, r in enumerate(rows, 1):
        sess_num = session_index_map.get(r["session_id"], idx)
        dt_label = str(r["date_time"])[:10]
        points.append({
            "session_num": sess_num,
            "date": dt_label,
            "session_label": f"Session {sess_num} ({dt_label})",
            "avg_diff": round(float(r["avg_diff"]), 1),
            "avg_left": round(float(r["avg_left"]), 1),
            "avg_right": round(float(r["avg_right"]), 1),
            "reps_count": int(r["rep_count"])
        })

    session_count = len(points)
    if session_count < 2:
        trend = "Insufficient data"
        summary = f"1 session analyzed (avg diff: {points[0]['avg_diff']}°). Need ≥ 2 sessions for symmetry trend."
    else:
        first_diff = points[0]["avg_diff"]
        last_diff = points[-1]["avg_diff"]
        diff_change = round(last_diff - first_diff, 1)

        if diff_change <= -2.0:
            trend = "Symmetry Improving ↗"
            summary = f"Bilateral difference narrowed from {first_diff}° to {last_diff}° (more balanced)."
        elif diff_change >= 2.5:
            trend = "Asymmetry Increasing ↘"
            summary = f"Bilateral difference widened from {first_diff}° to {last_diff}°."
        else:
            trend = "Symmetry Stable & Aligned ↔"
            summary = f"Bilateral alignment remained consistent across sessions (diff: {last_diff}°)."

    return {
        "supported": True,
        "has_data": True,
        "exercise": exercise,
        "session_count": session_count,
        "points": points,
        "trend": trend,
        "summary": summary
    }


# ==============================================================================
# 6. ADAPTIVE READINESS PROGRESSION
# ==============================================================================

def get_adaptive_readiness_progression(user_id: int, exercise: str) -> Dict[str, Any]:
    """Analyzes historical adaptive readiness scores across COMPLETED workout sessions."""
    conn = _get_connection()
    records = conn.execute("""
        SELECT a.*, w.start_time
        FROM adaptive_recommendations a
        INNER JOIN workout_sessions w ON a.session_id = w.session_id
        WHERE a.user_id = ? AND a.exercise = ? AND w.status = 'COMPLETED'
        ORDER BY w.start_time ASC, a.id ASC
    """, (user_id, exercise)).fetchall()

    if not records:
        return {
            "has_data": False,
            "exercise": exercise,
            "points": [],
            "trend": "Insufficient data",
            "summary": f"No completed adaptive workout recommendations recorded for {exercise}."
        }

    # Keep latest recommendation per completed session_id in chronological order
    dedup_records: Dict[str, sqlite3.Row] = {}
    for r in records:
        dedup_records[r["session_id"]] = r

    session_index_map = _get_completed_session_index_map(user_id)
    points = []
    for idx, r in enumerate(dedup_records.values(), 1):
        sess_num = session_index_map.get(r["session_id"], idx)
        dt_label = str(r["start_time"] or r["created_at"])[:10]
        points.append({
            "session_num": sess_num,
            "date": dt_label,
            "session_label": f"Session {sess_num} ({dt_label})",
            "readiness_score": int(r["readiness_score"]),
            "recommendation": r["recommendation"],
            "performance_trend": r["performance_trend"],
            "recommended_volume": f"{r['recommended_sets']} × {r['recommended_reps']}"
        })

    session_count = len(points)
    if session_count < 2:
        trend = "Insufficient data"
        summary = f"Latest readiness: {points[0]['readiness_score']}/100. Need ≥ 2 records for readiness progression."
    else:
        first_r = points[0]["readiness_score"]
        last_r = points[-1]["readiness_score"]
        diff = last_r - first_r

        if diff >= 8:
            trend = "Readiness Improving ↗"
            summary = f"Movement readiness score rose from {first_r} to {last_r}/100."
        elif diff <= -8:
            trend = "Readiness Declining ↘"
            summary = f"Movement readiness score drifted from {first_r} to {last_r}/100."
        else:
            trend = "Readiness Stable ↔"
            summary = f"Readiness remained steady across workouts (averaging ~{last_r}/100)."

    return {
        "has_data": True,
        "exercise": exercise,
        "session_count": session_count,
        "points": points,
        "trend": trend,
        "summary": summary
    }


# ==============================================================================
# 7. PERSONAL RECORDS
# ==============================================================================

def get_user_personal_records(user_id: int, exercise: Optional[str] = None) -> List[Dict[str, Any]]:
    """
    Extracts transparent personal fitness records based strictly on collected data.
    """
    conn = _get_connection()
    prs: List[Dict[str, Any]] = []

    # 1. Highest Completed Reps in a Single Workout (COMPLETED sessions only)
    query_reps = """
        SELECT e.reps, e.exercise_name, w.start_time AS record_date
        FROM exercises e
        INNER JOIN workout_sessions w ON e.session_id = w.session_id
        WHERE e.user_id = ? AND w.status = 'COMPLETED'
    """
    params_reps: List[Any] = [user_id]
    if exercise:
        query_reps += " AND e.exercise_name = ?"
        params_reps.append(exercise)
    query_reps += " ORDER BY e.reps DESC LIMIT 1"

    row_reps = conn.execute(query_reps, params_reps).fetchone()
    if row_reps and row_reps["reps"] > 0:
        prs.append({
            "category": "Volume Record",
            "title": "Max Reps in Single Workout",
            "value": f"{row_reps['reps']} Reps",
            "context": f"{row_reps['exercise_name']} on {str(row_reps['record_date'])[:10]}",
            "icon": "🏆"
        })

    # 2. Longest Workout Duration
    row_dur = conn.execute("""
        SELECT duration, start_time FROM workout_sessions
        WHERE user_id = ? AND status = 'COMPLETED' AND duration > 0
        ORDER BY duration DESC LIMIT 1
    """, (user_id,)).fetchone()
    if row_dur:
        dur_min = int(row_dur["duration"] // 60)
        dur_sec = int(row_dur["duration"] % 60)
        prs.append({
            "category": "Endurance Record",
            "title": "Longest Workout Duration",
            "value": f"{dur_min}m {dur_sec}s",
            "context": f"Session on {str(row_dur['start_time'])[:10]}",
            "icon": "⏱️"
        })

    # 3. Highest Movement Readiness Score (COMPLETED sessions only)
    query_readiness = """
        SELECT a.readiness_score, a.exercise, w.start_time AS record_date
        FROM adaptive_recommendations a
        INNER JOIN workout_sessions w ON a.session_id = w.session_id
        WHERE a.user_id = ? AND w.status = 'COMPLETED'
    """
    params_readiness: List[Any] = [user_id]
    if exercise:
        query_readiness += " AND a.exercise = ?"
        params_readiness.append(exercise)
    query_readiness += " ORDER BY a.readiness_score DESC LIMIT 1"

    row_readiness = conn.execute(query_readiness, params_readiness).fetchone()
    if row_readiness:
        prs.append({
            "category": "Movement Quality Record",
            "title": "Peak Movement Readiness",
            "value": f"{row_readiness['readiness_score']} / 100",
            "context": f"{row_readiness['exercise']} on {str(row_readiness['record_date'])[:10]}",
            "icon": "⚡"
        })

    # 4. Lowest Fatigue Deterioration Score (in a COMPLETED session with >= 6 reps)
    query_fatigue = """
        SELECT f.score, f.exercise, w.start_time AS record_date
        FROM fatigue_session_summary f
        INNER JOIN workout_sessions w ON f.session_id = w.session_id
        WHERE f.user_id = ? AND f.reps_analyzed >= 6 AND w.status = 'COMPLETED'
    """
    params_fatigue: List[Any] = [user_id]
    if exercise:
        query_fatigue += " AND f.exercise = ?"
        params_fatigue.append(exercise)
    query_fatigue += " ORDER BY f.score ASC LIMIT 1"

    row_fatigue = conn.execute(query_fatigue, params_fatigue).fetchone()
    if row_fatigue:
        prs.append({
            "category": "Stamina Record",
            "title": "Lowest Form Deterioration",
            "value": f"{row_fatigue['score']} / 100",
            "context": f"{row_fatigue['exercise']} on {str(row_fatigue['record_date'])[:10]}",
            "icon": "🛡️"
        })

    # 5. Best Bilateral Symmetry Alignment (lowest difference in a COMPLETED session >= 4 reps)
    if not exercise or exercise != "Lunges":
        query_sym = """
            SELECT AVG(m.value) AS avg_diff, m.exercise, w.start_time AS date_time
            FROM movement_measurements m
            INNER JOIN workout_sessions w ON m.session_id = w.session_id
            WHERE m.user_id = ? AND m.left_val IS NOT NULL AND m.right_val IS NOT NULL
              AND w.status = 'COMPLETED'
        """
        params_sym: List[Any] = [user_id]
        if exercise:
            query_sym += " AND m.exercise = ?"
            params_sym.append(exercise)
        query_sym += " GROUP BY m.session_id HAVING COUNT(*) >= 4 ORDER BY avg_diff ASC LIMIT 1"

        row_sym = conn.execute(query_sym, params_sym).fetchone()
        if row_sym and row_sym["avg_diff"] is not None:
            prs.append({
                "category": "Balance Record",
                "title": "Best Bilateral Symmetry",
                "value": f"{round(float(row_sym['avg_diff']), 1)}° Diff",
                "context": f"{row_sym['exercise']} on {str(row_sym['date_time'])[:10]}",
                "icon": "⚖️"
            })

    return prs


# ==============================================================================
# 8. PROGRESS SUMMARY SYNTHESIS
# ==============================================================================

def get_progress_summary(user_id: int, exercise: str) -> Dict[str, Any]:
    """
    Synthesizes all analytical threads into a concise, deterministic progress report.
    Answers:
    1. Am I improving?
    2. Is movement quality improving?
    3. Is fatigue getting better?
    4. Is symmetry improving?
    5. Am I consistent?
    """
    vol_res = get_exercise_volume_trend(user_id, exercise)
    qual_res = get_exercise_movement_quality_trend(user_id, exercise)
    fatigue_res = get_fatigue_progression_trend(user_id, exercise)
    sym_res = get_symmetry_progression_trend(user_id, exercise)
    readiness_res = get_adaptive_readiness_progression(user_id, exercise)
    cons_res = get_consistency_metrics(user_id)

    total_sessions = vol_res.get("session_count", 0)

    if total_sessions < 2:
        return {
            "has_sufficient_data": False,
            "session_count": total_sessions,
            "headline": "Building Historical Progress Baseline",
            "message": f"Completed {total_sessions} session(s) for {exercise}. At least 2 completed sessions are required to detect reliable performance trends.",
            "badges": {
                "Movement Quality": "Calibrating",
                "Volume Progression": "Establishing",
                "Fatigue Resistance": "Collecting Data",
                "Symmetry Balance": "Waiting for Data" if sym_res.get("supported", True) else "N/A (Unilateral)",
                "Workout Consistency": cons_res.get("consistency_rating", "Developing")
            },
            "takeaway": "Continue with your planned workouts to unlock full trend and progression analytics."
        }

    # Deterministic Synthesis
    takeaway_points = []
    if "Improving" in qual_res["trend"]:
        takeaway_points.append("Your movement range and depth have expanded over recent workouts.")
    elif "Compressing" in qual_res["trend"] or "Declining" in qual_res["trend"]:
        takeaway_points.append("Your movement range has shortened slightly; focus on reaching full depth on every set.")
    else:
        takeaway_points.append("Your movement depth remains consistent with your personal baseline.")

    if "Improving" in fatigue_res["trend"]:
        takeaway_points.append("Fatigue resistance is improving — you are maintaining cleaner form toward the end of sessions.")
    elif "Increasing" in fatigue_res["trend"]:
        takeaway_points.append("Within-session form deterioration has increased; consider adding 30s rest between sets.")

    if sym_res.get("supported") and "Improving" in sym_res["trend"]:
        takeaway_points.append("Left and right side movement has become more balanced.")

    takeaway = " ".join(takeaway_points)

    return {
        "has_sufficient_data": True,
        "session_count": total_sessions,
        "headline": "Progress Analytics Active",
        "message": f"Analyzed across {total_sessions} completed workout sessions.",
        "badges": {
            "Movement Quality": qual_res["trend"],
            "Volume Progression": vol_res["trend"],
            "Fatigue Resistance": fatigue_res["trend"],
            "Symmetry Balance": sym_res["trend"] if sym_res.get("supported", True) else "N/A (Unilateral)",
            "Workout Consistency": cons_res.get("consistency_rating", "Moderate")
        },
        "takeaway": takeaway
    }
