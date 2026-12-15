import sqlite3
import statistics
from typing import Dict, Any, List, Optional, Tuple
from services.persistence.exercise_repository import _get_connection
from services.persistence.fatigue_repository import get_user_fatigue_history
from services.persistence.session_repository import get_user_workout_sessions
from services.tracking.movement_fingerprint import get_exercise_movement_fingerprint
from services.tracking.symmetry_service import get_symmetry_analysis, is_symmetry_supported

# ==============================================================================
# CONFIGURATION & THRESHOLDS (Centralized & Conservative)
# ==============================================================================

# Minimum completed sessions required before an increase or trend can be asserted
MIN_SESSIONS_FOR_ADAPTATION = 2
ADAPTATION_HISTORY_LIMIT = 5

# Base weights for available readiness signals
READINESS_WEIGHTS = {
    "fatigue": 0.30,       # Fatigue resistance / lack of deterioration
    "quality": 0.25,       # Personal baseline alignment
    "trend": 0.20,         # Historical volume & consistency trend
    "symmetry": 0.15,      # Bilateral symmetry consistency
    "consistency": 0.10,   # Planned vs completed consistency
}

# Score thresholds for recommendation routing
READINESS_THRESHOLDS = {
    "PROGRESSION_MIN": 78,   # Score >= 78 required for progression
    "MAINTAIN_MIN": 45,      # Score 45-77: Maintain difficulty
    # Score < 45: Reduce difficulty
}

# Exercise specific joint & movement labels
EXERCISE_MOVEMENT_META: Dict[str, Dict[str, str]] = {
    "Squats": {
        "metric_label": "Squat Depth",
        "movement_name": "squat depth and knee angle",
        "primary_metric": "knee_angle",
    },
    "Push-ups": {
        "metric_label": "Push-up Depth",
        "movement_name": "elbow angle and depth",
        "primary_metric": "elbow_angle",
    },
    "Biceps Curls (Dumbbell)": {
        "metric_label": "Curl Flexion",
        "movement_name": "elbow flexion and arm control",
        "primary_metric": "elbow_angle",
    },
    "Shoulder Press": {
        "metric_label": "Overhead Extension",
        "movement_name": "overhead extension and lockout",
        "primary_metric": "elbow_angle",
    },
    "Lunges": {
        "metric_label": "Lunge Depth",
        "movement_name": "front knee depth and stability",
        "primary_metric": "front_knee_angle",
    },
}


def _is_valid_completed_session(record: Any) -> bool:
    """
    Returns True only when a history record represents a genuinely COMPLETED
    workout session with at least one completed set.
    """
    if not isinstance(record, dict):
        return False

    raw_sets = record.get("sets")
    try:
        sets_count = int(raw_sets) if raw_sets is not None else 0
    except (TypeError, ValueError):
        return False

    if sets_count <= 0:
        return False

    status = record.get("session_status")
    return isinstance(status, str) and status == "COMPLETED"


# ==============================================================================
# HISTORICAL DATA RETRIEVAL
# ==============================================================================

def get_exercise_session_history(
    user_id: int,
    exercise: str,
    limit: int = 5,
    only_completed: bool = False,
) -> List[Dict[str, Any]]:
    """
    Fetches the last N exercise records for a user, joined with associated
    workout session data. When only_completed is True, filters in SQL to
    COMPLETED sessions with at least one completed set before applying LIMIT.
    """
    conn = _get_connection()
    if only_completed:
        rows = conn.execute("""
            SELECT 
                e.id, e.user_id, e.exercise_name, e.reps, e.sets, e.time, e.session_id, e.created_at,
                w.duration AS session_duration, w.status AS session_status
            FROM exercises e
            INNER JOIN workout_sessions w ON e.session_id = w.session_id
            WHERE e.user_id = ? AND e.exercise_name = ?
              AND e.sets > 0 AND w.status = 'COMPLETED'
            ORDER BY e.created_at DESC, e.id DESC LIMIT ?
        """, (user_id, exercise, limit)).fetchall()
    else:
        rows = conn.execute("""
            SELECT 
                e.id, e.user_id, e.exercise_name, e.reps, e.sets, e.time, e.session_id, e.created_at,
                w.duration AS session_duration, w.status AS session_status
            FROM exercises e
            LEFT JOIN workout_sessions w ON e.session_id = w.session_id
            WHERE e.user_id = ? AND e.exercise_name = ?
            ORDER BY e.created_at DESC, e.id DESC LIMIT ?
        """, (user_id, exercise, limit)).fetchall()

    return [dict(r) for r in rows]


# ==============================================================================
# TREND CALCULATION
# ==============================================================================

def calculate_performance_trend(
    exercise_history: List[Dict[str, Any]],
    fatigue_history: List[sqlite3.Row]
) -> Tuple[str, str]:
    """
    Determines performance trend direction (Improving, Stable, Declining, Insufficient data)
    based on the last 3 to 5 completed sessions.
    
    Returns:
        (trend_key, trend_display)
        e.g. ("Improving", "Improving ↗")
    """
    if len(exercise_history) < MIN_SESSIONS_FOR_ADAPTATION:
        return ("Insufficient data", "Insufficient data")

    # Examine recent fatigue scores if available
    fatigue_scores = [f["score"] for f in fatigue_history[:3]] if fatigue_history else []

    # Examine rep volumes across recent sessions (ordered newest to oldest)
    reps_series = [h["reps"] for h in exercise_history]

    # Check if fatigue is repeatedly high
    high_fatigue_count = sum(1 for s in fatigue_scores if s >= 55)
    low_fatigue_count = sum(1 for s in fatigue_scores if s <= 28)

    # If recent fatigue is repeatedly high or reps dropped significantly
    if high_fatigue_count >= 2 or (fatigue_scores and fatigue_scores[0] >= 65):
        return ("Declining", "Declining ↘")

    if len(reps_series) >= 2:
        latest_reps = reps_series[0]
        prev_reps = reps_series[1]
        
        # If latest session collapsed in volume by more than 30%
        if prev_reps > 0 and (prev_reps - latest_reps) / prev_reps > 0.30:
            return ("Declining", "Declining ↘")

        # If volume is sustained or growing, and fatigue is low
        if latest_reps >= prev_reps and (not fatigue_scores or low_fatigue_count >= 1):
            if low_fatigue_count >= 2 or latest_reps > prev_reps:
                return ("Improving", "Improving ↗")

    return ("Stable", "Stable ↔")


# ==============================================================================
# CORE ADAPTIVE DECISION ENGINE
# ==============================================================================

def evaluate_workout_adaptation(
    user_id: int,
    exercise: str,
    current_sets: int,
    current_reps: int,
    session_id: Optional[str] = None
) -> Dict[str, Any]:
    """
    Evaluates historical and recent movement data to recommend whether to
    INCREASE, MAINTAIN, or DECREASE difficulty, or MAINTAIN with REST EMPHASIS.

    Combines:
    1. Movement quality vs Personal Movement Fingerprint
    2. Fatigue deterioration from Fatigue Analysis
    3. Left-Right Symmetry Analyzer results
    4. Multi-session workout performance trend
    5. Conservative safety rules & set/rep adjustment guidelines

    Returns a comprehensive, deterministic dictionary for UI display and persistence.
    """
    current_sets = max(1, int(current_sets))
    current_reps = max(1, int(current_reps))

    meta = EXERCISE_MOVEMENT_META.get(exercise, {
        "metric_label": "Movement Range",
        "movement_name": "movement execution",
        "primary_metric": "elbow_angle",
    })

    # 1. Fetch historical workout records and keep up to the latest 5 valid COMPLETED sessions
    raw_history = get_exercise_session_history(
        user_id,
        exercise,
        limit=ADAPTATION_HISTORY_LIMIT,
        only_completed=True,
    )
    exercise_history = [h for h in raw_history if _is_valid_completed_session(h)][:ADAPTATION_HISTORY_LIMIT]
    fatigue_history = get_user_fatigue_history(user_id, exercise=exercise)
    session_count = len(exercise_history)

    # 2. Check for Insufficient Data
    if session_count < MIN_SESSIONS_FOR_ADAPTATION:
        return {
            "is_ready": False,
            "session_count": session_count,
            "min_required": MIN_SESSIONS_FOR_ADAPTATION,
            "exercise": exercise,
            "readiness_score": 50,
            "performance_trend": "Insufficient data",
            "recommendation": "MAINTAIN CURRENT DIFFICULTY",
            "recommendation_badge": "🟢 MAINTAIN CURRENT DIFFICULTY",
            "current_sets": current_sets,
            "current_reps": current_reps,
            "recommended_sets": current_sets,
            "recommended_reps": current_reps,
            "primary_reason": f"Continue current workout and collect more session data to establish performance trends ({session_count}/{MIN_SESSIONS_FOR_ADAPTATION} sessions completed).",
            "reasons": [
                f"Completed {session_count} session(s) for {exercise}; need at least {MIN_SESSIONS_FOR_ADAPTATION} completed sessions to identify progression trends.",
                "Maintain current settings to establish a reliable movement baseline.",
            ],
            "signals": {
                "fatigue_score": None,
                "trend": "Insufficient data",
                "baseline_status": "Building baseline",
                "symmetry_status": "Waiting for data",
            }
        }

    # 3. Calculate Performance Trend
    trend_key, trend_display = calculate_performance_trend(exercise_history, fatigue_history)

    # 4. Extract Fatigue Analysis Signal
    latest_fatigue = fatigue_history[0] if fatigue_history else None
    latest_fatigue_score = int(latest_fatigue["score"]) if latest_fatigue else None
    latest_fatigue_classification = str(latest_fatigue["classification"]) if latest_fatigue else "No fatigue record"

    if latest_fatigue_score is not None:
        # Fatigue resistance signal: 0 deterioration = 100 resistance
        s_fatigue = max(0.0, 100.0 - float(latest_fatigue_score))
    else:
        # Neutral default if session was too short for fatigue analysis
        s_fatigue = 70.0

    # 5. Extract Personal Baseline Alignment Signal
    fp = get_exercise_movement_fingerprint(user_id=user_id, exercise=exercise, active_session_id=session_id)
    primary_metric_key = meta["primary_metric"]
    base_info = fp.get("baselines", {}).get(primary_metric_key, {})
    has_baseline = base_info.get("has_baseline", False)

    s_quality = None
    baseline_desc = "Building personal baseline"
    if has_baseline:
        # Check current session comparison if available
        curr_session_metric = fp.get("current_session", {}).get(primary_metric_key)
        comparison = curr_session_metric.get("comparison") if isinstance(curr_session_metric, dict) else None
        raw_z = comparison.get("z_score") if isinstance(comparison, dict) else None
        if raw_z is not None:
            z_val = abs(float(raw_z))
            if z_val <= 1.0:
                s_quality = 100.0
                baseline_desc = "Consistent with personal baseline"
            elif z_val <= 2.0:
                s_quality = 75.0
                baseline_desc = "Slight variation from personal baseline"
            else:
                s_quality = 40.0
                baseline_desc = "Noticeable deviation from personal baseline"
        else:
            s_quality = 85.0
            baseline_desc = "Personal baseline established"

    # 6. Extract Trend Signal
    if trend_key == "Improving":
        s_trend = 95.0
    elif trend_key == "Stable":
        s_trend = 75.0
    else:
        s_trend = 35.0

    # 7. Extract Symmetry Signal
    sym = get_symmetry_analysis(user_id=user_id, exercise=exercise, active_session_id=session_id)
    sym_supported = is_symmetry_supported(exercise)
    s_sym = None
    sym_desc = "Not supported for this exercise" if not sym_supported else "Waiting for bilateral data"

    if sym_supported:
        s_stats = sym.get("session_stats")
        if s_stats and s_stats.get("has_data"):
            status_text = s_stats["classification"]["status"]
            if status_text == "Relatively symmetrical":
                s_sym = 100.0
                sym_desc = f"Bilateral symmetry aligned ({s_stats['avg_diff']}° diff)"
            elif status_text == "Moderate asymmetry":
                s_sym = 65.0
                sym_desc = f"Moderate bilateral asymmetry ({s_stats['avg_diff']}° diff)"
            else:
                s_sym = 35.0
                sym_desc = f"High bilateral asymmetry ({s_stats['avg_diff']}° diff)"

    # 8. Extract Workout Consistency Signal
    s_consistency = 80.0
    if exercise_history:
        completed_reps = sum(max(0, int(h.get("reps") or 0)) for h in exercise_history)
        expected_reps = sum(int(h["sets"]) * max(1, current_reps) for h in exercise_history)
        if expected_reps > 0:
            ratio = completed_reps / expected_reps
            if ratio >= 0.90:
                s_consistency = 100.0
            elif ratio >= 0.70:
                s_consistency = 75.0
            else:
                s_consistency = 50.0

    # 9. Compute Weighted Composite Readiness Score (0 - 100)
    # Renormalize across only available signals; missing signals never default to zero
    active_signals: List[Tuple[float, float]] = [
        (READINESS_WEIGHTS["fatigue"], s_fatigue),
        (READINESS_WEIGHTS["trend"], s_trend),
        (READINESS_WEIGHTS["consistency"], s_consistency),
    ]

    if s_quality is not None:
        active_signals.append((READINESS_WEIGHTS["quality"], s_quality))
    if s_sym is not None:
        active_signals.append((READINESS_WEIGHTS["symmetry"], s_sym))

    total_weight = sum(w for w, _ in active_signals)
    weighted_sum = sum(w * val for w, val in active_signals)
    readiness_score = int(round(weighted_sum / total_weight))
    readiness_score = max(0, min(100, readiness_score))

    # 10. Recommendation Rules & Hard Safeguards
    # Rule 1: Never increase if fatigue deterioration is significant (score >= 60)
    # Rule 2: Never increase if trend is Declining
    # Rule 3: Prefer conservative MAINTAIN when signals conflict
    reasons: List[str] = []
    recommended_sets = current_sets
    recommended_reps = current_reps
    rec_type = "MAINTAIN CURRENT DIFFICULTY"
    rec_badge = "🟢 MAINTAIN CURRENT DIFFICULTY"

    # Evaluate DECREASE DIFFICULTY
    if (
        readiness_score < READINESS_THRESHOLDS["MAINTAIN_MIN"]
        or (latest_fatigue_score is not None and latest_fatigue_score >= 60)
        or trend_key == "Declining"
    ):
        rec_type = "DECREASE DIFFICULTY"
        rec_badge = "🟠 REDUCE DIFFICULTY"

        # Conservative decrement: reps -2 (floor at 5), or sets -1 (floor at 2)
        if current_reps > 6:
            recommended_reps = max(5, current_reps - 2)
        elif current_sets > 2:
            recommended_sets = current_sets - 1

        if latest_fatigue_score is not None and latest_fatigue_score >= 60:
            reasons.append(f"Recent session showed significant movement deterioration (fatigue score: {latest_fatigue_score}/100).")
        if trend_key == "Declining":
            reasons.append("Recent performance trend indicates declining volume or repetition consistency.")
        if s_quality is not None and s_quality <= 50:
            reasons.append(f"Movement range has drifted from your personal baseline for {exercise}.")
        reasons.append("Reducing volume temporarily allows technique reset and prevents cumulative fatigue.")

    # Evaluate MAINTAIN WITH REST EMPHASIS
    elif (
        latest_fatigue_score is not None
        and 35 <= latest_fatigue_score < 60
        and trend_key != "Improving"
    ):
        rec_type = "MAINTAIN DIFFICULTY + REST EMPHASIS"
        rec_badge = "🟡 MAINTAIN DIFFICULTY + REST EMPHASIS"
        recommended_sets = current_sets
        recommended_reps = current_reps

        reasons.append(f"Movement quality was acceptable, but mild fatigue deterioration was detected (score: {latest_fatigue_score}/100).")
        reasons.append(f"Maintain current sets and reps ({current_sets} × {current_reps}), but consider adding 30–60s rest between sets.")
        if sym_desc:
            reasons.append(f"Symmetry status: {sym_desc}.")

    # Evaluate INCREASE DIFFICULTY (Strict conditions)
    elif (
        readiness_score >= READINESS_THRESHOLDS["PROGRESSION_MIN"]
        and (latest_fatigue_score is None or latest_fatigue_score <= 28)
        and trend_key in ("Improving", "Stable")
        and session_count >= MIN_SESSIONS_FOR_ADAPTATION
        and (s_quality is None or s_quality >= 75.0)
        and (s_sym is None or s_sym >= 65.0)
    ):
        rec_type = "INCREASE DIFFICULTY"
        rec_badge = "🔵 CONSIDER SMALL PROGRESSION"

        # Conservative increment: reps +1 or +2 (cap at 15 before adding a set)
        if current_reps < 12:
            recommended_reps = current_reps + 1
        elif current_reps < 15:
            recommended_reps = current_reps + 1
        elif current_sets < 5:
            recommended_sets = current_sets + 1
            recommended_reps = max(8, current_reps - 2)
        else:
            recommended_reps = current_reps + 1

        reasons.append(f"Movement mechanics and {meta['movement_name']} have remained highly consistent.")
        if latest_fatigue_score is not None:
            reasons.append(f"Recent fatigue deterioration remains low ({latest_fatigue_score}/100).")
        reasons.append(f"Performance trend across the last {session_count} sessions is {trend_display}.")
        if has_baseline and s_quality and s_quality >= 75:
            reasons.append(f"Movement depth is within or exceeding your personal baseline.")
        if sym_supported and s_sym and s_sym >= 65:
            reasons.append(f"Bilateral symmetry remains well-aligned.")

    # Default: MAINTAIN CURRENT DIFFICULTY
    else:
        rec_type = "MAINTAIN CURRENT DIFFICULTY"
        rec_badge = "🟢 MAINTAIN CURRENT DIFFICULTY"
        recommended_sets = current_sets
        recommended_reps = current_reps

        reasons.append("Recent movement quality and pacing are stable across sessions.")
        if latest_fatigue_score is not None:
            reasons.append(f"Fatigue level is manageable (score: {latest_fatigue_score}/100).")
        reasons.append(f"Maintain current volume ({current_sets} sets × {current_reps} reps) to solidify execution consistency.")
        if sym_supported and s_sym:
            reasons.append(f"Symmetry status: {sym_desc}.")

    primary_reason = reasons[0] if reasons else "Maintain current difficulty based on recent performance."

    return {
        "is_ready": True,
        "session_count": session_count,
        "exercise": exercise,
        "readiness_score": readiness_score,
        "performance_trend": trend_display,
        "recommendation": rec_type,
        "recommendation_badge": rec_badge,
        "current_sets": current_sets,
        "current_reps": current_reps,
        "recommended_sets": recommended_sets,
        "recommended_reps": recommended_reps,
        "primary_reason": primary_reason,
        "reasons": reasons,
        "signals": {
            "fatigue_score": latest_fatigue_score,
            "fatigue_classification": latest_fatigue_classification,
            "trend": trend_display,
            "baseline_status": baseline_desc,
            "symmetry_status": sym_desc,
        }
    }
