import statistics
from typing import Dict, Any, List, Optional
from services.persistence.movement_repository import (
    get_historical_measurements,
    get_session_measurements
)

# Minimum repetitions/observations required before a baseline is considered established
MIN_BASELINE_OBSERVATIONS = 5

METRIC_CONFIG: Dict[str, Dict[str, Any]] = {
    "knee_angle": {
        "label": "Knee Angle (Depth)",
        "unit": "°",
        "tolerance": 2.0,
        "higher_meaning": "Shallower than personal baseline",
        "lower_meaning": "Deeper than personal baseline",
    },
    "back_angle": {
        "label": "Back Angle",
        "unit": "°",
        "tolerance": 2.5,
        "higher_meaning": "More upright than personal baseline",
        "lower_meaning": "More forward-leaning than personal baseline",
    },
    "elbow_angle": {
        "label": "Elbow Angle",
        "unit": "°",
        "tolerance": 2.5,
        "higher_meaning": "Above personal baseline",
        "lower_meaning": "Below personal baseline",
    },
    "front_knee_angle": {
        "label": "Front Knee Angle",
        "unit": "°",
        "tolerance": 2.5,
        "higher_meaning": "Shallower depth than personal baseline",
        "lower_meaning": "Deeper depth than personal baseline",
    },
    "torso_angle": {
        "label": "Torso Angle",
        "unit": "°",
        "tolerance": 2.5,
        "higher_meaning": "Above personal baseline",
        "lower_meaning": "Below personal baseline",
    },
    "rep_duration": {
        "label": "Repetition Tempo",
        "unit": "s",
        "tolerance": 0.3,
        "higher_meaning": "Slower tempo than personal baseline",
        "lower_meaning": "Faster tempo than personal baseline",
    },
}


def calculate_metric_baseline(
    user_id: int,
    exercise: str,
    metric: str,
    exclude_session_id: Optional[str] = None
) -> Dict[str, Any]:
    """
    Computes statistical baseline for a specific user, exercise, and metric.
    Filters out the currently running session to compare against prior history.
    """
    rows = get_historical_measurements(
        user_id=user_id,
        exercise=exercise,
        metric=metric,
        exclude_session_id=exclude_session_id
    )

    values = [row["value"] for row in rows]
    count = len(values)

    cfg = METRIC_CONFIG.get(metric, {
        "label": metric.replace("_", " ").title(),
        "unit": "",
        "tolerance": 1.0,
        "higher_meaning": "Higher than baseline",
        "lower_meaning": "Lower than baseline"
    })

    if count < MIN_BASELINE_OBSERVATIONS:
        return {
            "has_baseline": False,
            "metric": metric,
            "label": cfg["label"],
            "unit": cfg["unit"],
            "count": count,
            "threshold": MIN_BASELINE_OBSERVATIONS,
            "message": f"Building baseline ({count}/{MIN_BASELINE_OBSERVATIONS} reps recorded)"
        }

    mean_val = round(statistics.mean(values), 1)
    std_val = round(statistics.stdev(values), 1) if count > 1 else 0.0
    median_val = round(statistics.median(values), 1)
    min_val = round(min(values), 1)
    max_val = round(max(values), 1)

    return {
        "has_baseline": True,
        "metric": metric,
        "label": cfg["label"],
        "unit": cfg["unit"],
        "count": count,
        "mean": mean_val,
        "std": std_val,
        "median": median_val,
        "min": min_val,
        "max": max_val,
        "threshold": MIN_BASELINE_OBSERVATIONS,
        "display_range": f"{mean_val}{cfg['unit']} ± {std_val}{cfg['unit']}"
    }


def compare_value_to_baseline(
    current_value: float,
    baseline: Dict[str, Any]
) -> Dict[str, Any]:
    """
    Compares a single current measurement or session average against the user's baseline.
    Avoids clinical/medical claims and produces clear, descriptive fitness insights.
    """
    if not baseline.get("has_baseline"):
        return {
            "status": "Building baseline",
            "interpretation": baseline.get("message", "Not enough workout history yet."),
            "z_score": 0.0,
            "diff": 0.0,
            "is_outlier": False
        }

    metric = baseline["metric"]
    cfg = METRIC_CONFIG.get(metric, {})
    mean_val = baseline["mean"]
    std_val = baseline["std"]

    # Use a floor tolerance to avoid division by zero or overly narrow bands
    min_tolerance = cfg.get("tolerance", 1.0)
    effective_sigma = max(std_val, min_tolerance)

    diff = round(current_value - mean_val, 1)
    z_score = round(diff / effective_sigma, 2)

    unit = baseline.get("unit", "")

    if abs(z_score) <= 1.0:
        status = "Within personal range"
        interpretation = f"Movement is consistent with your baseline ({mean_val}{unit} ± {std_val}{unit})."
        is_outlier = False
    elif z_score > 1.0:
        status = "Above personal baseline"
        interpretation = cfg.get("higher_meaning", f"Higher than personal baseline ({mean_val}{unit}).")
        is_outlier = z_score > 2.0
    else:
        status = "Below personal baseline"
        interpretation = cfg.get("lower_meaning", f"Lower than personal baseline ({mean_val}{unit}).")
        is_outlier = z_score < -2.0

    return {
        "status": status,
        "interpretation": interpretation,
        "z_score": z_score,
        "diff": diff,
        "is_outlier": is_outlier,
        "current_display": f"{round(current_value, 1)}{unit}",
        "baseline_display": baseline["display_range"]
    }


def get_exercise_movement_fingerprint(
    user_id: int,
    exercise: str,
    active_session_id: Optional[str] = None
) -> Dict[str, Any]:
    """
    Generates a full movement fingerprint summary for the given user and exercise:
    - Baseline stats for all relevant metrics from prior completed workouts.
    - Current session averages and per-metric comparisons.
    """
    # Determine the relevant metrics for this exercise
    if exercise == "Squats":
        metrics = ["knee_angle", "back_angle", "rep_duration"]
    elif exercise == "Push-ups":
        metrics = ["elbow_angle", "rep_duration"]
    elif exercise == "Biceps Curls (Dumbbell)":
        metrics = ["elbow_angle", "rep_duration"]
    elif exercise == "Shoulder Press":
        metrics = ["elbow_angle", "rep_duration"]
    elif exercise == "Lunges":
        metrics = ["front_knee_angle", "torso_angle", "rep_duration"]
    else:
        metrics = ["rep_duration"]

    baselines: Dict[str, Any] = {}
    for m in metrics:
        baselines[m] = calculate_metric_baseline(
            user_id=user_id,
            exercise=exercise,
            metric=m,
            exclude_session_id=active_session_id
        )

    # Fetch current session measurements if an active session is running
    current_session_stats: Dict[str, Any] = {}
    if active_session_id:
        sess_rows = get_session_measurements(active_session_id, exercise=exercise)
        # Group values by metric
        grouped: Dict[str, List[float]] = {}
        for r in sess_rows:
            grouped.setdefault(r["metric"], []).append(r["value"])

        for m in metrics:
            vals = grouped.get(m, [])
            if vals:
                curr_avg = round(statistics.mean(vals), 1)
                latest_val = round(vals[-1], 1)
                comp = compare_value_to_baseline(curr_avg, baselines[m])
                current_session_stats[m] = {
                    "count": len(vals),
                    "average": curr_avg,
                    "latest": latest_val,
                    "comparison": comp
                }

    has_any_baseline = any(b.get("has_baseline", False) for b in baselines.values())

    return {
        "user_id": user_id,
        "exercise": exercise,
        "has_any_baseline": has_any_baseline,
        "baselines": baselines,
        "current_session": current_session_stats
    }
