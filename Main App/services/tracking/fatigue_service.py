import math
import statistics
from typing import Dict, Any, List, Optional, Tuple
from services.persistence.exercise_repository import _get_connection
from services.tracking.movement_fingerprint import get_exercise_movement_fingerprint
from services.tracking.symmetry_service import is_symmetry_supported

# ==============================================================================
# CONFIGURATION & THRESHOLDS (Centralized, easily configurable)
# ==============================================================================

# Minimum completed repetitions required before fatigue analysis can begin.
# 5 early baseline reps + at least 1 recent rep = 6 reps minimum.
MIN_REPS_FOR_FATIGUE = 6

# Window sizes
EARLY_WINDOW_SIZE = 5
RECENT_WINDOW_MIN_SIZE = 3
RECENT_WINDOW_MAX_SIZE = 5

# Classification thresholds for movement deterioration score (0 - 100)
# Engineering thresholds, NOT medical thresholds.
FATIGUE_THRESHOLDS = {
    "STABLE_MAX": 29,       # 0 - 29: Stable movement
    "MILD_MAX": 59,         # 30 - 59: Mild movement deterioration
    # 60 - 100: Significant movement deterioration
}

# Exercise metric directionality mapping
# is_smaller_better_rom: True if a smaller joint angle represents deeper movement (flexion/depth)
# False if a larger angle represents fuller movement (overhead extension)
EXERCISE_ROM_CONFIG: Dict[str, Dict[str, Any]] = {
    "Squats": {
        "primary_metric": "knee_angle",
        "label": "Squat Depth (Knee Angle)",
        "unit": "°",
        "is_smaller_better_rom": True,   # Lower angle = deeper squat
        "rom_loss_reference": 25.0,      # 25% shallower = 100 deterioration index
    },
    "Push-ups": {
        "primary_metric": "elbow_angle",
        "label": "Push-up Depth (Elbow Angle)",
        "unit": "°",
        "is_smaller_better_rom": True,   # Lower angle = deeper push-up
        "rom_loss_reference": 25.0,
    },
    "Biceps Curls (Dumbbell)": {
        "primary_metric": "elbow_angle",
        "label": "Peak Curl Flexion (Elbow Angle)",
        "unit": "°",
        "is_smaller_better_rom": True,   # Lower angle = fuller curl contraction
        "rom_loss_reference": 25.0,
    },
    "Shoulder Press": {
        "primary_metric": "elbow_angle",
        "label": "Overhead Extension (Elbow Angle)",
        "unit": "°",
        "is_smaller_better_rom": False,  # Higher angle = full overhead lockout
        "rom_loss_reference": 20.0,      # 20% loss of overhead extension = 100 deterioration index
    },
    "Lunges": {
        "primary_metric": "front_knee_angle",
        "label": "Lunge Depth (Knee Angle)",
        "unit": "°",
        "is_smaller_better_rom": True,   # Lower angle = deeper lunge
        "rom_loss_reference": 25.0,
    },
}

# Base weights for available deterioration indicators
WEIGHTS = {
    "rom": 0.35,        # Range of motion loss
    "duration": 0.25,   # Repetition duration increase (slower movement)
    "variability": 0.15,# Rep consistency / variance increase
    "baseline": 0.15,   # Deviation from historical personal baseline
    "symmetry": 0.10,   # Bilateral asymmetry increase
}

# Scaling references for normalization to 0 - 100
DURATION_INCREASE_REFERENCE_PCT = 50.0  # +50% slower rep duration = 100
VARIABILITY_INCREASE_REFERENCE_PCT = 100.0 # +100% higher stdev = 100
BASELINE_Z_SCORE_REFERENCE = 2.5        # 2.5 std devs worse than personal baseline = 100
SYMMETRY_DIFF_INCREASE_REFERENCE_DEG = 10.0 # 10.0° increase in L-R difference = 100


# ==============================================================================
# DATA RETRIEVAL HELPERS
# ==============================================================================

def get_session_rep_data(session_id: str, exercise: str) -> Dict[str, Any]:
    """
    Fetches and groups rep-level movement measurements for a specific session and exercise.
    Returns ordered lists of measurements indexed by repetition number.
    """
    conn = _get_connection()
    rows = conn.execute("""
        SELECT metric, value, rep_index, left_val, right_val, created_at
        FROM movement_measurements
        WHERE session_id = ? AND exercise = ?
        ORDER BY rep_index ASC, id ASC
    """, (session_id, exercise)).fetchall()

    reps_data: Dict[int, Dict[str, Any]] = {}
    for r in rows:
        rep_idx = r["rep_index"]
        if rep_idx <= 0:
            continue
        if rep_idx not in reps_data:
            reps_data[rep_idx] = {
                "rep_index": rep_idx,
                "metrics": {},
                "symmetry_diff": None,
                "left_val": None,
                "right_val": None,
            }
        reps_data[rep_idx]["metrics"][r["metric"]] = float(r["value"])
        if r["left_val"] is not None and r["right_val"] is not None:
            reps_data[rep_idx]["left_val"] = float(r["left_val"])
            reps_data[rep_idx]["right_val"] = float(r["right_val"])
            reps_data[rep_idx]["symmetry_diff"] = float(r["value"])

    sorted_reps = [reps_data[k] for k in sorted(reps_data.keys())]
    return {
        "total_reps": len(sorted_reps),
        "reps": sorted_reps
    }


# ==============================================================================
# CLASSIFICATION LOGIC
# ==============================================================================

def classify_movement_deterioration(score: int) -> Dict[str, str]:
    """
    Classifies movement deterioration into neutral fitness movement categories.
    Does NOT use medical or clinical terminology.
    """
    if score <= FATIGUE_THRESHOLDS["STABLE_MAX"]:
        return {
            "status": "Stable movement",
            "badge": "🟢",
            "css_class": "status-stable",
            "summary": "Movement mechanics, range of motion, and pacing remain consistent across repetitions."
        }
    elif score <= FATIGUE_THRESHOLDS["MILD_MAX"]:
        return {
            "status": "Mild movement deterioration",
            "badge": "🟡",
            "css_class": "status-mild",
            "summary": "Slight changes in depth, tempo, or movement consistency detected compared to early repetitions."
        }
    else:
        return {
            "status": "Significant movement deterioration",
            "badge": "🟠",
            "css_class": "status-significant",
            "summary": "Noticeable decline in range of motion, pacing, or symmetry detected across recent repetitions."
        }


def generate_neutral_coaching_message(
    classification: str,
    rom_change_pct: float,
    dur_change_pct: float,
    var_change_pct: float,
    sym_change_deg: float,
    exercise: str
) -> str:
    """
    Generates an objective, fitness-grounded coaching suggestion based on the
    strongest contributing factor. Completely avoids medical or diagnosis terms.
    """
    if classification == "Stable movement":
        return "Excellent pacing and form consistency. Keep moving with steady control."

    # Identify primary contributor
    indicators = [
        ("rom", rom_change_pct, "Your movement depth and range of motion have decreased relative to early reps. Focus on full range of motion or reduce load."),
        ("dur", dur_change_pct, "Your repetition tempo has slowed considerably compared to early sets. Maintain a controlled, rhythmic pace or take a brief breather."),
        ("var", var_change_pct, "Your repetition consistency has become more variable across recent reps. Take a short pause to reset your technique."),
        ("sym", sym_change_deg * 5.0, "Movement symmetry between left and right sides has become less consistent. Ensure balanced effort across both sides.")
    ]

    # Sort by magnitude of deterioration
    indicators.sort(key=lambda x: x[1], reverse=True)
    top_name, top_val, top_msg = indicators[0]

    if classification == "Significant movement deterioration":
        return f"{top_msg} Consider taking a 60–90 second rest before your next set to restore movement quality."
    else:
        return f"{top_msg} Maintain mindful execution on each repetition."


# ==============================================================================
# CORE FATIGUE / MOVEMENT DETERIORATION CALCULATION
# ==============================================================================

def calculate_session_fatigue(
    user_id: int,
    exercise: str,
    session_id: str
) -> Dict[str, Any]:
    """
    Performs comprehensive fatigue-aware movement analysis for the specified
    workout session and exercise.

    Compares the early-session reference window (first 5 reps) against the
    recent rolling window (last 3-5 reps).

    Computes:
    1. Range-of-motion deterioration
    2. Repetition duration deterioration (tempo slowdown)
    3. Movement variability increase
    4. Personal movement baseline deviation
    5. Left-right symmetry deterioration (where available)

    Returns a standardized dictionary ready for UI presentation or persistence.
    """
    session_data = get_session_rep_data(session_id, exercise)
    reps = session_data["reps"]
    total_reps = len(reps)

    cfg = EXERCISE_ROM_CONFIG.get(exercise, {
        "primary_metric": "elbow_angle",
        "label": "Joint Angle",
        "unit": "°",
        "is_smaller_better_rom": True,
        "rom_loss_reference": 25.0
    })
    rom_metric = cfg["primary_metric"]
    smaller_is_deeper = cfg["is_smaller_better_rom"]

    # Minimum data check
    if total_reps < MIN_REPS_FOR_FATIGUE:
        return {
            "status": "collecting",
            "is_ready": False,
            "reps_analyzed": total_reps,
            "min_required": MIN_REPS_FOR_FATIGUE,
            "exercise": exercise,
            "score": 0,
            "classification": {
                "status": "Collecting Data",
                "badge": "⚪",
                "css_class": "status-collecting",
                "summary": "Collecting more repetitions for fatigue analysis."
            },
            "message": f"Collecting more repetitions for fatigue analysis ({total_reps}/{MIN_REPS_FOR_FATIGUE} reps completed).",
            "indicators": {},
            "coaching_message": "Establish your movement baseline by completing a few more repetitions."
        }

    # Split into Early Reference Window and Recent Rolling Window
    # Early window: reps 1..5 (index 0..4)
    early_window = reps[:EARLY_WINDOW_SIZE]

    # Recent window: last 3 to 5 reps
    recent_count = min(RECENT_WINDOW_MAX_SIZE, max(RECENT_WINDOW_MIN_SIZE, total_reps - 2))
    recent_window = reps[-recent_count:]

    # -------------------------------------------------------------------------
    # 1. RANGE OF MOTION (ROM) ANALYSIS
    # -------------------------------------------------------------------------
    early_rom_vals = [
        r["metrics"][rom_metric] for r in early_window
        if rom_metric in r["metrics"] and r["metrics"][rom_metric] is not None
    ]
    recent_rom_vals = [
        r["metrics"][rom_metric] for r in recent_window
        if rom_metric in r["metrics"] and r["metrics"][rom_metric] is not None
    ]

    has_rom = len(early_rom_vals) >= 3 and len(recent_rom_vals) >= 2
    rom_loss_pct = 0.0
    early_rom_avg = 0.0
    recent_rom_avg = 0.0

    if has_rom:
        early_rom_avg = statistics.mean(early_rom_vals)
        recent_rom_avg = statistics.mean(recent_rom_vals)

        if smaller_is_deeper:
            # E.g. Squat, Push-up, Curl: smaller angle = deeper.
            # If recent angle is larger, depth deteriorated.
            diff = recent_rom_avg - early_rom_avg
            denom = max(10.0, early_rom_avg)
            rom_loss_pct = max(0.0, (diff / denom) * 100.0)
        else:
            # E.g. Shoulder Press: larger angle = fuller extension.
            # If recent angle is smaller, extension deteriorated.
            diff = early_rom_avg - recent_rom_avg
            denom = max(10.0, early_rom_avg)
            rom_loss_pct = max(0.0, (diff / denom) * 100.0)

    # Normalize ROM indicator (0 - 100)
    ref_rom_loss = cfg.get("rom_loss_reference", 25.0)
    i_rom = min(100.0, (rom_loss_pct / ref_rom_loss) * 100.0) if has_rom else None

    # -------------------------------------------------------------------------
    # 2. REPETITION DURATION (TEMPO) ANALYSIS
    # -------------------------------------------------------------------------
    early_dur_vals = [
        r["metrics"]["rep_duration"] for r in early_window
        if "rep_duration" in r["metrics"] and r["metrics"]["rep_duration"] is not None
    ]
    recent_dur_vals = [
        r["metrics"]["rep_duration"] for r in recent_window
        if "rep_duration" in r["metrics"] and r["metrics"]["rep_duration"] is not None
    ]

    has_duration = len(early_dur_vals) >= 3 and len(recent_dur_vals) >= 2
    dur_increase_pct = 0.0
    early_dur_avg = 0.0
    recent_dur_avg = 0.0

    if has_duration:
        early_dur_avg = statistics.mean(early_dur_vals)
        recent_dur_avg = statistics.mean(recent_dur_vals)
        if early_dur_avg > 0.1:
            dur_diff = recent_dur_avg - early_dur_avg
            dur_increase_pct = max(0.0, (dur_diff / early_dur_avg) * 100.0)

    i_duration = min(100.0, (dur_increase_pct / DURATION_INCREASE_REFERENCE_PCT) * 100.0) if has_duration else None

    # -------------------------------------------------------------------------
    # 3. MOVEMENT VARIABILITY ANALYSIS
    # -------------------------------------------------------------------------
    # Measures how much recent repetitions vary compared to early repetitions.
    # We examine the standard deviation of the primary ROM metric.
    has_variability = len(early_rom_vals) >= 3 and len(recent_rom_vals) >= 2
    var_increase_pct = 0.0
    early_var_std = 0.0
    recent_var_std = 0.0

    if has_variability:
        early_var_std = statistics.stdev(early_rom_vals) if len(early_rom_vals) > 1 else 0.0
        recent_var_std = statistics.stdev(recent_rom_vals) if len(recent_rom_vals) > 1 else 0.0

        if early_var_std > 0.5:
            var_diff = recent_var_std - early_var_std
            var_increase_pct = max(0.0, (var_diff / early_var_std) * 100.0)
        else:
            # Baseline consistency was extremely tight; scale absolute std difference
            var_diff = max(0.0, recent_var_std - early_var_std)
            var_increase_pct = min(100.0, var_diff * 20.0)

    i_variability = min(100.0, (var_increase_pct / VARIABILITY_INCREASE_REFERENCE_PCT) * 100.0) if has_variability else None

    # -------------------------------------------------------------------------
    # 4. PERSONAL BASELINE INTEGRATION
    # -------------------------------------------------------------------------
    # Uses the Personal Movement Fingerprint baseline where established
    fp = get_exercise_movement_fingerprint(user_id=user_id, exercise=exercise, active_session_id=session_id)
    base_info = fp.get("baselines", {}).get(rom_metric, {})
    has_baseline = base_info.get("has_baseline", False)
    baseline_z_dev = 0.0
    baseline_status_text = "Building personal baseline"

    i_baseline = None
    if has_baseline and has_rom:
        base_mean = base_info.get("mean", 0.0)
        base_std = base_info.get("std", 1.0)
        effective_std = max(2.0, base_std)

        if smaller_is_deeper:
            # If recent is larger than baseline mean, movement is shallower
            dev = recent_rom_avg - base_mean
            if dev > 0:
                baseline_z_dev = dev / effective_std
        else:
            # If recent is smaller than baseline mean, extension is lower
            dev = base_mean - recent_rom_avg
            if dev > 0:
                baseline_z_dev = dev / effective_std

        i_baseline = min(100.0, max(0.0, (baseline_z_dev / BASELINE_Z_SCORE_REFERENCE) * 100.0))
        if baseline_z_dev < 1.0:
            baseline_status_text = "Within normal personal variation"
        elif baseline_z_dev < 2.0:
            baseline_status_text = f"Slightly off personal baseline (+{dev:.1f}{cfg['unit']})"
        else:
            baseline_status_text = f"Noticeable baseline deviation (+{dev:.1f}{cfg['unit']})"
    elif has_baseline:
        baseline_status_text = "Baseline established"

    # -------------------------------------------------------------------------
    # 5. SYMMETRY INTEGRATION
    # -------------------------------------------------------------------------
    # Checks if left-right difference has increased between early and recent reps
    sym_supported = is_symmetry_supported(exercise)
    early_sym_diffs = [
        r["symmetry_diff"] for r in early_window
        if r["symmetry_diff"] is not None
    ]
    recent_sym_diffs = [
        r["symmetry_diff"] for r in recent_window
        if r["symmetry_diff"] is not None
    ]

    has_symmetry = sym_supported and len(early_sym_diffs) >= 2 and len(recent_sym_diffs) >= 2
    early_sym_avg = 0.0
    recent_sym_avg = 0.0
    sym_diff_change = 0.0
    i_symmetry = None

    if has_symmetry:
        early_sym_avg = statistics.mean(early_sym_diffs)
        recent_sym_avg = statistics.mean(recent_sym_diffs)
        sym_diff_change = recent_sym_avg - early_sym_avg
        # Only penalize if asymmetry increased
        sym_worsened = max(0.0, sym_diff_change)
        i_symmetry = min(100.0, (sym_worsened / SYMMETRY_DIFF_INCREASE_REFERENCE_DEG) * 100.0)

    # -------------------------------------------------------------------------
    # 6. COMPOSITE DETERIORATION SCORE (0 - 100)
    # -------------------------------------------------------------------------
    # Combine only the signals that are actually available.
    # Do NOT force missing signals to zero; renormalize available weights.
    active_weights: List[Tuple[float, float]] = []

    if i_rom is not None:
        active_weights.append((WEIGHTS["rom"], i_rom))
    if i_duration is not None:
        active_weights.append((WEIGHTS["duration"], i_duration))
    if i_variability is not None:
        active_weights.append((WEIGHTS["variability"], i_variability))
    if i_baseline is not None:
        active_weights.append((WEIGHTS["baseline"], i_baseline))
    if i_symmetry is not None:
        active_weights.append((WEIGHTS["symmetry"], i_symmetry))

    if active_weights:
        total_weight = sum(w for w, _ in active_weights)
        weighted_sum = sum(w * val for w, val in active_weights)
        final_score = int(round(weighted_sum / total_weight))
    else:
        final_score = 0

    final_score = max(0, min(100, final_score))
    classification = classify_movement_deterioration(final_score)

    coaching_message = generate_neutral_coaching_message(
        classification=classification["status"],
        rom_change_pct=rom_loss_pct,
        dur_change_pct=dur_increase_pct,
        var_change_pct=var_increase_pct,
        sym_change_deg=max(0.0, sym_diff_change),
        exercise=exercise
    )

    return {
        "status": "active",
        "is_ready": True,
        "reps_analyzed": total_reps,
        "exercise": exercise,
        "score": final_score,
        "classification": classification,
        "coaching_message": coaching_message,
        "indicators": {
            "rom": {
                "label": cfg["label"],
                "unit": cfg["unit"],
                "available": has_rom,
                "early_avg": round(early_rom_avg, 1),
                "recent_avg": round(recent_rom_avg, 1),
                "change_pct": round(rom_loss_pct, 1),
                "score_component": round(i_rom, 1) if i_rom is not None else None,
                "display": f"↓ {rom_loss_pct:.1f}%" if rom_loss_pct > 1.0 else "Consistent depth",
            },
            "duration": {
                "label": "Rep Duration (Tempo)",
                "unit": "s",
                "available": has_duration,
                "early_avg": round(early_dur_avg, 2),
                "recent_avg": round(recent_dur_avg, 2),
                "change_pct": round(dur_increase_pct, 1),
                "score_component": round(i_duration, 1) if i_duration is not None else None,
                "display": f"↑ {dur_increase_pct:.1f}%" if dur_increase_pct > 1.0 else "Consistent pacing",
            },
            "variability": {
                "label": "Movement Variability",
                "unit": "°",
                "available": has_variability,
                "early_std": round(early_var_std, 1),
                "recent_std": round(recent_var_std, 1),
                "change_pct": round(var_increase_pct, 1),
                "score_component": round(i_variability, 1) if i_variability is not None else None,
                "display": f"↑ {var_increase_pct:.1f}%" if var_increase_pct > 1.0 else "Consistent execution",
            },
            "baseline": {
                "label": "Personal Baseline",
                "available": has_baseline,
                "status_text": baseline_status_text,
                "z_deviation": round(baseline_z_dev, 2),
                "score_component": round(i_baseline, 1) if i_baseline is not None else None,
                "display": baseline_status_text,
            },
            "symmetry": {
                "label": "L–R Symmetry Difference",
                "unit": "°",
                "supported": sym_supported,
                "available": has_symmetry,
                "early_diff": round(early_sym_avg, 1) if has_symmetry else None,
                "recent_diff": round(recent_sym_avg, 1) if has_symmetry else None,
                "change_deg": round(sym_diff_change, 1) if has_symmetry else 0.0,
                "score_component": round(i_symmetry, 1) if i_symmetry is not None else None,
                "display": f"↑ {sym_diff_change:.1f}°" if has_symmetry and sym_diff_change > 0.5 else ("Relatively symmetrical" if has_symmetry else ("Not supported" if not sym_supported else "Waiting for bilateral data")),
            }
        }
    }
