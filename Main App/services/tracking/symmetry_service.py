import statistics
from typing import Dict, Any, List, Optional
from services.persistence.movement_repository import (
    get_session_symmetry,
    get_historical_symmetry,
)

# Minimum repetitions/observations required before a baseline is established
MIN_SYMMETRY_BASELINE_OBSERVATIONS = 5

# Centralized, configurable symmetry classification thresholds (in degrees)
SYMMETRY_CONFIG: Dict[str, Dict[str, Any]] = {
    "default": {
        "low_threshold": 5.0,
        "moderate_threshold": 12.0,
    },
    "Squats": {
        "supported": True,
        "metric_name": "knee_angle",
        "label": "Knee Angle",
        "unit": "°",
        "low_threshold": 6.0,
        "moderate_threshold": 14.0,
    },
    "Biceps Curls (Dumbbell)": {
        "supported": True,
        "metric_name": "elbow_angle",
        "label": "Elbow Angle",
        "unit": "°",
        "low_threshold": 6.0,
        "moderate_threshold": 14.0,
    },
    "Shoulder Press": {
        "supported": True,
        "metric_name": "elbow_angle",
        "label": "Elbow Angle",
        "unit": "°",
        "low_threshold": 6.0,
        "moderate_threshold": 14.0,
    },
    "Push-ups": {
        "supported": True,
        "metric_name": "elbow_angle",
        "label": "Elbow Angle",
        "unit": "°",
        "low_threshold": 6.0,
        "moderate_threshold": 14.0,
    },
    "Lunges": {
        "supported": False,
        "reason": "Lunges are unilateral lead-leg movements and do not support simultaneous bilateral symmetry per repetition.",
    },
}


def is_symmetry_supported(exercise: str) -> bool:
    """Checks whether bilateral movement symmetry analysis is supported for an exercise."""
    cfg = SYMMETRY_CONFIG.get(exercise)
    if not cfg:
        return False
    return cfg.get("supported", False)


def get_exercise_symmetry_config(exercise: str) -> Dict[str, Any]:
    """Retrieves the configuration for an exercise."""
    return SYMMETRY_CONFIG.get(exercise, SYMMETRY_CONFIG["default"])


def classify_symmetry(difference: float, exercise: str) -> Dict[str, str]:
    """
    Classifies movement symmetry difference using neutral fitness movement analytics language.
    Does NOT make clinical or medical claims.
    """
    cfg = get_exercise_symmetry_config(exercise)
    low_thresh = cfg.get("low_threshold", 5.0)
    mod_thresh = cfg.get("moderate_threshold", 12.0)

    diff = abs(float(difference))

    if diff <= low_thresh:
        return {
            "status": "Relatively symmetrical",
            "interpretation": f"Left and right sides moved with close alignment (diff: {diff:.1f}°).",
            "badge": "🟢"
        }
    elif diff <= mod_thresh:
        return {
            "status": "Moderate asymmetry",
            "interpretation": f"Noticeable difference between left and right side movement (diff: {diff:.1f}°).",
            "badge": "🟡"
        }
    else:
        return {
            "status": "High asymmetry",
            "interpretation": f"Significant difference between left and right side movement (diff: {diff:.1f}°).",
            "badge": "🟠"
        }


def get_session_symmetry_stats(
    session_id: str,
    exercise: str
) -> Dict[str, Any]:
    """
    Computes session-level symmetry statistics across all valid repetitions in a workout session:
    - average left value
    - average right value
    - average absolute difference
    - maximum difference
    - number of valid repetitions analyzed
    """
    rows = get_session_symmetry(session_id=session_id, exercise=exercise)

    if not rows:
        return {
            "has_data": False,
            "valid_reps_count": 0,
            "message": "No bilateral symmetry observations recorded yet for this session."
        }

    left_vals = [float(r["left_val"]) for r in rows if r["left_val"] is not None]
    right_vals = [float(r["right_val"]) for r in rows if r["right_val"] is not None]
    diffs = [float(r["value"]) for r in rows if r["value"] is not None]

    if not diffs:
        return {
            "has_data": False,
            "valid_reps_count": 0,
            "message": "No valid bilateral symmetry data available."
        }

    avg_left = round(statistics.mean(left_vals), 1) if left_vals else 0.0
    avg_right = round(statistics.mean(right_vals), 1) if right_vals else 0.0
    avg_diff = round(statistics.mean(diffs), 1)
    max_diff = round(max(diffs), 1)
    min_diff = round(min(diffs), 1)

    latest_left = round(left_vals[-1], 1) if left_vals else 0.0
    latest_right = round(right_vals[-1], 1) if right_vals else 0.0
    latest_diff = round(diffs[-1], 1)

    classification = classify_symmetry(avg_diff, exercise)
    latest_classification = classify_symmetry(latest_diff, exercise)

    return {
        "has_data": True,
        "valid_reps_count": len(diffs),
        "avg_left": avg_left,
        "avg_right": avg_right,
        "avg_diff": avg_diff,
        "max_diff": max_diff,
        "min_diff": min_diff,
        "latest_left": latest_left,
        "latest_right": latest_right,
        "latest_diff": latest_diff,
        "classification": classification,
        "latest_classification": latest_classification
    }


def get_personal_symmetry_baseline(
    user_id: int,
    exercise: str,
    metric_name: str,
    exclude_session_id: Optional[str] = None
) -> Dict[str, Any]:
    """
    Calculates a user's personal symmetry baseline difference across previous completed sessions.
    """
    metric_key = f"{metric_name}_diff"
    rows = get_historical_symmetry(
        user_id=user_id,
        exercise=exercise,
        metric=metric_key,
        exclude_session_id=exclude_session_id
    )

    diff_values = [float(r["value"]) for r in rows if r["value"] is not None]
    count = len(diff_values)

    if count < MIN_SYMMETRY_BASELINE_OBSERVATIONS:
        return {
            "has_baseline": False,
            "count": count,
            "threshold": MIN_SYMMETRY_BASELINE_OBSERVATIONS,
            "message": f"Building personal symmetry baseline ({count}/{MIN_SYMMETRY_BASELINE_OBSERVATIONS} reps recorded)"
        }

    mean_diff = round(statistics.mean(diff_values), 1)
    std_diff = round(statistics.stdev(diff_values), 1) if count > 1 else 0.0
    min_diff = round(min(diff_values), 1)
    max_diff = round(max(diff_values), 1)

    return {
        "has_baseline": True,
        "count": count,
        "mean_diff": mean_diff,
        "std_diff": std_diff,
        "min_diff": min_diff,
        "max_diff": max_diff,
        "threshold": MIN_SYMMETRY_BASELINE_OBSERVATIONS,
        "display_range": f"{mean_diff}° ± {std_diff}°"
    }


def compare_symmetry_to_baseline(
    current_diff: float,
    baseline: Dict[str, Any]
) -> Dict[str, Any]:
    """
    Compares the current session symmetry difference against the user's historical symmetry baseline.
    Distinguishes general classification from personal baseline comparison.
    """
    if not baseline.get("has_baseline"):
        return {
            "status": "Building baseline",
            "interpretation": baseline.get("message", "Building personal symmetry baseline."),
            "diff_from_baseline": 0.0
        }

    mean_diff = baseline["mean_diff"]
    std_diff = baseline["std_diff"]
    effective_sigma = max(std_diff, 1.0)

    delta = round(current_diff - mean_diff, 1)

    if current_diff > (mean_diff + effective_sigma):
        status = "Higher difference than usual"
        interpretation = f"Current left-right difference ({current_diff:.1f}°) is higher than your personal baseline ({mean_diff:.1f}°)."
    elif current_diff < max(0.0, mean_diff - effective_sigma):
        status = "More symmetrical than usual"
        interpretation = f"Current left-right difference ({current_diff:.1f}°) is lower than your personal baseline ({mean_diff:.1f}°)."
    else:
        status = "Consistent with personal baseline"
        interpretation = f"Current left-right difference ({current_diff:.1f}°) matches your typical symmetry baseline."

    return {
        "status": status,
        "interpretation": interpretation,
        "diff_from_baseline": delta
    }


def get_symmetry_analysis(
    user_id: int,
    exercise: str,
    active_session_id: Optional[str] = None
) -> Dict[str, Any]:
    """
    High-level aggregator producing complete symmetry analytics:
    1. Support validation.
    2. Session-level symmetry statistics.
    3. General classification (Relatively symmetrical / Moderate / High).
    4. Personal symmetry baseline.
    5. Comparison against personal baseline.
    """
    cfg = get_exercise_symmetry_config(exercise)
    if not cfg.get("supported", False):
        return {
            "supported": False,
            "exercise": exercise,
            "reason": cfg.get("reason", "Left-right symmetry analysis is not supported for this exercise.")
        }

    metric_name = cfg["metric_name"]
    metric_label = cfg.get("label", metric_name)
    unit = cfg.get("unit", "°")

    # 1. Historical baseline
    baseline = get_personal_symmetry_baseline(
        user_id=user_id,
        exercise=exercise,
        metric_name=metric_name,
        exclude_session_id=active_session_id
    )

    # 2. Session statistics
    session_stats: Optional[Dict[str, Any]] = None
    baseline_comp: Optional[Dict[str, Any]] = None

    if active_session_id:
        session_stats = get_session_symmetry_stats(
            session_id=active_session_id,
            exercise=exercise
        )
        if session_stats.get("has_data"):
            baseline_comp = compare_symmetry_to_baseline(
                current_diff=session_stats["avg_diff"],
                baseline=baseline
            )

    return {
        "supported": True,
        "exercise": exercise,
        "metric_name": metric_name,
        "metric_label": metric_label,
        "unit": unit,
        "baseline": baseline,
        "session_stats": session_stats,
        "baseline_comparison": baseline_comp
    }
