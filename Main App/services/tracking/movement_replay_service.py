from typing import Dict, Any, List, Optional, Tuple
from dataclasses import dataclass, asdict

from services.persistence.movement_replay_repository import (
    get_rep_trajectory,
    get_session_reps_list,
    get_early_rep_trajectory
)
from services.persistence.movement_repository import get_session_measurements
from services.tracking.movement_fingerprint import get_exercise_movement_fingerprint
from services.tracking.fatigue_service import calculate_session_fatigue
from services.persistence.fatigue_repository import get_user_fatigue_history


# Exercise specific geometry and nominal setup / lockout angles
EXERCISE_STANDARDS: Dict[str, Dict[str, Any]] = {
    "Squats": {
        "metric_label": "Knee Angle (Squat Depth)",
        "unit": "°",
        "is_smaller_better_rom": True,
        "setup_angle": 168.0,
        "standard_peak": 80.0,
        "tolerance": 6.0,
    },
    "Push-ups": {
        "metric_label": "Elbow Angle (Push-up Depth)",
        "unit": "°",
        "is_smaller_better_rom": True,
        "setup_angle": 160.0,
        "standard_peak": 85.0,
        "tolerance": 6.0,
    },
    "Biceps Curls (Dumbbell)": {
        "metric_label": "Elbow Angle (Curl Flexion)",
        "unit": "°",
        "is_smaller_better_rom": True,
        "setup_angle": 155.0,
        "standard_peak": 55.0,
        "tolerance": 6.0,
    },
    "Shoulder Press": {
        "metric_label": "Elbow Angle (Overhead Extension)",
        "unit": "°",
        "is_smaller_better_rom": False,
        "setup_angle": 85.0,
        "standard_peak": 165.0,
        "tolerance": 6.0,
    },
    "Lunges": {
        "metric_label": "Front Knee Angle (Lunge Depth)",
        "unit": "°",
        "is_smaller_better_rom": True,
        "setup_angle": 160.0,
        "standard_peak": 85.0,
        "tolerance": 6.0,
    },
}

PHASE_NAMES = {
    0: "0% — Setup / Beginning",
    25: "25% — Early Descent / Flexion",
    50: "50% — Inflection Point / Peak Depth",
    75: "75% — Return / Extension",
    100: "100% — Completion / Lockout",
}


def get_available_session_reps(session_id: str, exercise: str) -> List[int]:
    """Retrieves all available repetition numbers recorded for this session and exercise."""
    return get_session_reps_list(session_id, exercise)


def get_reference_trajectory(
    user_id: int,
    exercise: str,
    session_id: str,
    target_rep: int
) -> Tuple[List[Dict[str, Any]], str, float]:
    """
    Selects the most authoritative reference trajectory for the repetition:
    Priority 1: User's historical personal movement baseline
    Priority 2: An early fresh repetition from the same session (e.g. Rep 1 or 2)
    Priority 3: Exercise standard form reference

    Returns:
        (reference_phase_points, source_name, reference_peak)
    """
    std = EXERCISE_STANDARDS.get(exercise, EXERCISE_STANDARDS["Squats"])
    setup_ang = std["setup_angle"]

    # Priority 1: Personal Movement Fingerprint
    fp = get_exercise_movement_fingerprint(user_id=user_id, exercise=exercise, active_session_id=session_id)
    primary_metric_key = "knee_angle" if exercise == "Squats" else ("front_knee_angle" if exercise == "Lunges" else "elbow_angle")
    base_info = fp.get("baselines", {}).get(primary_metric_key, {})

    if base_info.get("has_baseline"):
        b_mean = float(base_info["mean"])
        source_name = f"Personal Movement Baseline ({base_info['display_range']})"
        ref_peak = b_mean

        # Construct smooth 5-phase curve around personal baseline
        mid_desc = round(setup_ang + 0.5 * (b_mean - setup_ang), 1)
        mid_asc = round(b_mean + 0.5 * (setup_ang - b_mean), 1)
        ref_points = [
            {"phase_pct": 0, "angle": setup_ang},
            {"phase_pct": 25, "angle": mid_desc},
            {"phase_pct": 50, "angle": b_mean},
            {"phase_pct": 75, "angle": mid_asc},
            {"phase_pct": 100, "angle": setup_ang},
        ]
        return ref_points, source_name, ref_peak

    # Priority 2: Early fresh repetition from the same session (Rep 1 or 2, if different from target)
    if target_rep > 1:
        early_rows = get_early_rep_trajectory(session_id, exercise, preferred_rep=1)
        if early_rows and len(early_rows) >= 5:
            ref_points = [
                {"phase_pct": r["phase_pct"], "angle": float(r["primary_angle"])}
                for r in early_rows
            ]
            peak_val = float(early_rows[2]["primary_angle"]) if len(early_rows) > 2 else float(early_rows[0]["primary_angle"])
            return ref_points, "Early Session Reference (Rep 1)", peak_val

    # Priority 3: Standard Form Reference
    std_peak = std["standard_peak"]
    mid_desc = round(setup_ang + 0.5 * (std_peak - setup_ang), 1)
    mid_asc = round(std_peak + 0.5 * (setup_ang - std_peak), 1)
    ref_points = [
        {"phase_pct": 0, "angle": setup_ang},
        {"phase_pct": 25, "angle": mid_desc},
        {"phase_pct": 50, "angle": std_peak},
        {"phase_pct": 75, "angle": mid_asc},
        {"phase_pct": 100, "angle": setup_ang},
    ]
    return ref_points, "Standard Form Reference", std_peak


def analyze_rep_replay(
    user_id: int,
    session_id: str,
    exercise: str,
    rep_index: int
) -> Dict[str, Any]:
    """
    Performs analytical movement replay for a selected repetition.
    Reconstructs the 5-phase trajectory, compares it against the personal or early reference,
    identifies the exact point of largest deviation, and generates 'What Went Wrong?' insights.
    """
    std = EXERCISE_STANDARDS.get(exercise, EXERCISE_STANDARDS["Squats"])
    smaller_is_deeper = std["is_smaller_better_rom"]

    # 1. Retrieve actual repetition trajectory
    traj_rows = get_rep_trajectory(session_id, exercise, rep_index)
    has_db_trajectory = len(traj_rows) >= 5
    confidence = "STRONG EVIDENCE" if has_db_trajectory else "ESTIMATED MODEL"

    actual_points: List[Dict[str, Any]] = []
    status_note = ""
    left_angle = None
    right_angle = None
    secondary_angle = None

    if has_db_trajectory:
        for r in traj_rows:
            actual_points.append({
                "phase_pct": r["phase_pct"],
                "phase_label": PHASE_NAMES.get(r["phase_pct"], f"{r['phase_pct']}%"),
                "angle": float(r["primary_angle"]),
                "secondary_angle": float(r["secondary_angle"]) if r["secondary_angle"] is not None else None,
            })
            if r["phase_pct"] == 50:
                left_angle = float(r["left_angle"]) if r["left_angle"] is not None else None
                right_angle = float(r["right_angle"]) if r["right_angle"] is not None else None
                secondary_angle = float(r["secondary_angle"]) if r["secondary_angle"] is not None else None
                status_note = str(r["status_note"] or "")
    else:
        # Fallback to movement_measurements if older session without 5-phase rows
        sess_rows = get_session_measurements(session_id, exercise)
        rep_rows = [r for r in sess_rows if r["rep_index"] == rep_index]
        primary_metric = "knee_angle" if exercise == "Squats" else ("front_knee_angle" if exercise == "Lunges" else "elbow_angle")
        peak_row = next((r for r in rep_rows if r["metric"] == primary_metric), None)

        if not peak_row:
            return {
                "has_replay_data": False,
                "exercise": exercise,
                "session_id": session_id,
                "rep_index": rep_index,
                "message": f"Replay data is not available for repetition {rep_index} in this session."
            }

        peak_val = float(peak_row["value"])
        setup_val = std["setup_angle"]
        mid_desc = round(setup_val + 0.5 * (peak_val - setup_val), 1)
        mid_asc = round(peak_val + 0.5 * (setup_val - peak_val), 1)

        actual_points = [
            {"phase_pct": 0, "phase_label": PHASE_NAMES[0], "angle": setup_val},
            {"phase_pct": 25, "phase_label": PHASE_NAMES[25], "angle": mid_desc},
            {"phase_pct": 50, "phase_label": PHASE_NAMES[50], "angle": peak_val},
            {"phase_pct": 75, "phase_label": PHASE_NAMES[75], "angle": mid_asc},
            {"phase_pct": 100, "phase_label": PHASE_NAMES[100], "angle": setup_val},
        ]

    # 2. Retrieve authoritative reference trajectory
    ref_points, ref_source, ref_peak = get_reference_trajectory(user_id, exercise, session_id, rep_index)

    # 3. Calculate deviation across each phase
    observed_peak = actual_points[2]["angle"] if len(actual_points) > 2 else actual_points[0]["angle"]
    phase_deviations = []
    max_dev_val = 0.0
    max_dev_phase_pct = 50

    for i in range(min(len(actual_points), len(ref_points))):
        act_ang = actual_points[i]["angle"]
        ref_ang = ref_points[i]["angle"]
        diff = round(act_ang - ref_ang, 1)
        abs_diff = abs(diff)

        phase_deviations.append({
            "phase_pct": actual_points[i]["phase_pct"],
            "phase_label": actual_points[i].get("phase_label", f"{actual_points[i]['phase_pct']}%"),
            "actual_angle": act_ang,
            "reference_angle": ref_ang,
            "difference": diff,
            "abs_difference": abs_diff,
        })

        if abs_diff > max_dev_val:
            max_dev_val = abs_diff
            max_dev_phase_pct = actual_points[i]["phase_pct"]

    # 4. Contextualize with Fatigue Analysis
    fatigue_context = None
    fatigue_info = calculate_session_fatigue(user_id=user_id, exercise=exercise, session_id=session_id)
    if fatigue_info.get("is_ready") and rep_index >= 5:
        f_cls = fatigue_info["classification"]["status"]
        if f_cls != "Stable movement":
            fatigue_context = f"This repetition occurred during {f_cls.lower()} (session score: {fatigue_info['score']}/100)."

    # 5. Contextualize with Bilateral Symmetry
    symmetry_context = None
    if left_angle is not None and right_angle is not None:
        sym_diff = round(abs(left_angle - right_angle), 1)
        if sym_diff >= 10.0:
            symmetry_context = f"Bilateral asymmetry observed at peak depth: Left {left_angle}° vs Right {right_angle}° (diff: {sym_diff}°)."

    # 6. Determine Issue Category, Severity, and Explanations
    issue_category = "Clean Execution"
    severity = "OPTIMAL"
    what_went_wrong = "Movement trajectory matched reference standards with close alignment throughout all phases."
    why_it_matters = "Consistent movement mechanics maintain optimal muscular tension and stable joint tracking."
    correction = "Continue moving with this controlled cadence and depth."

    # Analyze deviation direction
    if smaller_is_deeper:
        # E.g. Squat, Push-up, Curl, Lunge: smaller angle is deeper
        depth_diff = observed_peak - ref_peak
        if depth_diff > 14.0 or max_dev_val > 15.0:
            severity = "HIGH"
            issue_category = "Reduced Range of Motion"
            what_went_wrong = f"Movement stopped significantly earlier than expected, reaching only {observed_peak}° knee/elbow flexion."
            why_it_matters = f"Incomplete depth (+{round(depth_diff, 1)}° shallower) reduces target muscle recruitment and shortens the effective stimulus."
            correction = "Control your descent and focus on reaching full depth before driving back up."
        elif depth_diff > 6.0 or max_dev_val > 7.0:
            severity = "MODERATE"
            issue_category = "Mild Depth Compression"
            what_went_wrong = f"Mild loss of depth detected at inflection point ({observed_peak}° vs reference {ref_peak}°)."
            why_it_matters = "Slightly shorter range of motion, often caused by emerging fatigue or rushing the reversal phase."
            correction = "Pause momentarily at the bottom position to confirm full range before reversing."
    else:
        # E.g. Shoulder Press: larger angle is fuller overhead lockout
        ext_diff = ref_peak - observed_peak
        if ext_diff > 14.0 or max_dev_val > 15.0:
            severity = "HIGH"
            issue_category = "Incomplete Overhead Lockout"
            what_went_wrong = f"Arms did not reach full overhead extension, stopping at {observed_peak}° (reference: {ref_peak}°)."
            why_it_matters = "Cutting the lockout short unloads the shoulders prematurely and leads to uneven pressing leverage."
            correction = "Press fully upward until your arms reach a comfortable vertical lockout overhead."
        elif ext_diff > 6.0 or max_dev_val > 7.0:
            severity = "MODERATE"
            issue_category = "Slight Extension Limitation"
            what_went_wrong = f"Overhead extension was slightly limited at the top phase ({observed_peak}° vs reference {ref_peak}°)."
            why_it_matters = "Mild loss of overhead extension."
            correction = "Focus on a complete overhead finish on each rep."

    # Secondary checks (Torso lean or hip sag)
    if secondary_angle is not None and exercise == "Squats" and secondary_angle < 125.0:
        what_went_wrong += f" Forward torso inclination reached {round(secondary_angle, 1)}°."
        why_it_matters += " Leaning forward transfers mechanical stress from the quadriceps to the spinal erectors."
        correction += " Keep chest elevated and eyes forward."

    if symmetry_context:
        why_it_matters += f" {symmetry_context}"

    deviation_phase_label = PHASE_NAMES.get(max_dev_phase_pct, f"{max_dev_phase_pct}% of rep")

    return {
        "has_replay_data": True,
        "exercise": exercise,
        "session_id": session_id,
        "rep_index": rep_index,
        "confidence": confidence,
        "metric_label": std["metric_label"],
        "unit": std["unit"],
        "issue_category": issue_category,
        "severity": severity,
        "observed_peak": round(observed_peak, 1),
        "reference_peak": round(ref_peak, 1),
        "maximum_deviation": round(max_dev_val, 1),
        "deviation_phase": deviation_phase_label,
        "deviation_phase_pct": max_dev_phase_pct,
        "reference_source": ref_source,
        "what_went_wrong": what_went_wrong,
        "why_it_matters": why_it_matters,
        "correction": correction,
        "fatigue_context": fatigue_context,
        "symmetry_context": symmetry_context,
        "actual_trajectory": actual_points,
        "reference_trajectory": ref_points,
        "phase_comparisons": phase_deviations,
    }
