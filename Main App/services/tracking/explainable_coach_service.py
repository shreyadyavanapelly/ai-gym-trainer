from typing import Dict, Any, List, Optional
from dataclasses import dataclass, asdict

from services.tracking.movement_fingerprint import get_exercise_movement_fingerprint
from services.tracking.fatigue_service import calculate_session_fatigue
from services.tracking.symmetry_service import get_symmetry_analysis, is_symmetry_supported
from services.tracking.adaptive_workout_service import evaluate_workout_adaptation
from services.persistence.fatigue_repository import get_user_fatigue_history


@dataclass
class CoachingInsight:
    category: str               # FORM, FATIGUE, SYMMETRY, BASELINE, PERFORMANCE, WORKOUT_RECOMMENDATION
    severity: str               # INFO, LOW, MODERATE, HIGH
    confidence: str             # STRONG EVIDENCE, MODERATE EVIDENCE, LIMITED DATA
    metric: str                 # e.g., "Knee Angle (Squat Depth)", "Rep Duration"
    observed_value: str         # e.g., "96.4°", "2.6s", "12.0° diff"
    reference_value: str        # e.g., "82.0° (early reps)", "1.7s (early avg)", "80.0°–85.0° (baseline)"
    deviation: str              # e.g., "+14.4° shallower (+17.6%)", "+0.9s slower (+52.9%)"
    what_happened: str          # Concise statement of observed phenomenon
    why: str                    # Biomechanical / pacing / fatigue cause
    baseline_comparison: str    # Comparison to personal movement baseline
    actionable_correction: str  # Practical, non-medical next step
    priority_score: int         # Sorting key (100 = critical, 40 = informational)


# Severity badge mappings for UI rendering
SEVERITY_BADGES = {
    "HIGH": "🟠 High Attention",
    "MODERATE": "🟡 Moderate Focus",
    "LOW": "🔵 Minor Note",
    "INFO": "🟢 Positive / Info",
}

CATEGORY_ICONS = {
    "FORM": "📐 Form & Mechanics",
    "FATIGUE": "⏳ Fatigue & Pacing",
    "SYMMETRY": "⚖️ Bilateral Symmetry",
    "BASELINE": "🧬 Personal Baseline",
    "PERFORMANCE": "⭐ Performance Stability",
    "WORKOUT_RECOMMENDATION": "🏋️ Workout Adaptation",
}


def generate_explainable_coaching_insights(
    user_id: int,
    exercise: str,
    session_id: Optional[str] = None,
    live_metrics: Optional[Dict[str, Any]] = None,
    current_sets: int = 3,
    current_reps: int = 10,
    max_insights: int = 4
) -> List[Dict[str, Any]]:
    """
    Produces deterministic, structured, evidence-backed coaching insights by synthesizing:
    1. Personal Movement Fingerprint (baseline alignment)
    2. Fatigue-Aware Movement Analysis (within-session deterioration)
    3. Left-Right Symmetry Analyzer (bilateral mechanics)
    4. Adaptive Workout Intelligence (progression/recovery recommendations)
    5. Real-time form metrics (posture, alignment, joint angles)

    Returns top 3-5 prioritized, non-duplicate CoachingInsight objects as dicts.
    """
    insights: List[CoachingInsight] = []

    # -------------------------------------------------------------------------
    # 1. FATIGUE & PACING ANALYSIS
    # -------------------------------------------------------------------------
    fatigue_data = None
    if session_id:
        fatigue_data = calculate_session_fatigue(user_id=user_id, exercise=exercise, session_id=session_id)
    
    # If active session has no ready fatigue data, check latest completed session
    if not fatigue_data or not fatigue_data.get("is_ready"):
        past_fatigue = get_user_fatigue_history(user_id=user_id, exercise=exercise)
        if past_fatigue:
            latest_f = past_fatigue[0]
            fatigue_data = {
                "is_ready": True,
                "score": int(latest_f["score"]),
                "classification": {"status": latest_f["classification"]},
                "reps_analyzed": latest_f["reps_analyzed"],
                "indicators": {
                    "rom": {"change_pct": latest_f["rom_change_pct"], "available": True},
                    "duration": {"change_pct": latest_f["duration_change_pct"], "available": True},
                    "variability": {"change_pct": latest_f["variability_change_pct"], "available": True},
                    "symmetry": {"change_deg": latest_f["symmetry_change_deg"], "available": True},
                }
            }

    if fatigue_data and fatigue_data.get("is_ready"):
        f_score = fatigue_data["score"]
        f_class = fatigue_data["classification"]["status"]
        ind = fatigue_data.get("indicators", {})
        reps_n = fatigue_data.get("reps_analyzed", 0)
        confidence = "STRONG EVIDENCE" if reps_n >= 8 else "MODERATE EVIDENCE"

        rom_ind = ind.get("rom", {})
        dur_ind = ind.get("duration", {})
        var_ind = ind.get("variability", {})
        sym_ind = ind.get("symmetry", {})

        rom_chg = rom_ind.get("change_pct", 0.0)
        dur_chg = dur_ind.get("change_pct", 0.0)
        var_chg = var_ind.get("change_pct", 0.0)

        # A. Significant Form Deterioration
        if f_score >= 60 or f_class == "Significant movement deterioration":
            evidence_parts = []
            if rom_chg > 5.0:
                evidence_parts.append(f"Range of motion decreased by {rom_chg:.1f}%")
            if dur_chg > 10.0:
                evidence_parts.append(f"Rep duration increased by {dur_chg:.1f}%")
            if var_chg > 15.0:
                evidence_parts.append(f"Movement variability widened by {var_chg:.1f}%")

            evidence_str = "; ".join(evidence_parts) if evidence_parts else f"Cumulative deterioration score: {f_score}/100"

            insights.append(CoachingInsight(
                category="FATIGUE",
                severity="HIGH",
                confidence=confidence,
                metric="Movement Deterioration Score",
                observed_value=f"{f_score} / 100",
                reference_value="< 30 / 100 (Stable threshold)",
                deviation=f"+{f_score - 29} above stable threshold",
                what_happened="Movement quality deteriorated noticeably during recent repetitions.",
                why=f"Accumulated training strain caused rep tempo to slow and range of motion to compress ({evidence_str}).",
                baseline_comparison="Recent reps diverged markedly from the consistent mechanics established at the start of your session.",
                actionable_correction="Pause the set or take a full 90-second rest before continuing to prevent further form breakdown.",
                priority_score=100
            ))

        # B. Mild Deterioration
        elif f_score >= 30 or f_class == "Mild movement deterioration":
            primary_factor = "repetition tempo" if dur_chg > rom_chg else "movement depth"
            change_val = dur_chg if dur_chg > rom_chg else rom_chg

            insights.append(CoachingInsight(
                category="FATIGUE",
                severity="MODERATE",
                confidence=confidence,
                metric="Rep Pacing & Depth Consistency",
                observed_value=f"Deterioration Score: {f_score} / 100",
                reference_value="Early session baseline",
                deviation=f"+{change_val:.1f}% shift in {primary_factor}",
                what_happened=f"Mild decline in {primary_factor} detected across recent repetitions.",
                why=f"Your {primary_factor} is shifting as fatigue begins to set in, but overall mechanics remain controlled.",
                baseline_comparison="Movement is still within safe boundaries, but diverging slightly from your initial repetitions.",
                actionable_correction="Maintain mindful pacing on the next repetition and ensure full joint extension.",
                priority_score=85
            ))

        # C. Stable Movement Performance
        elif f_score < 30 and reps_n >= 6:
            insights.append(CoachingInsight(
                category="PERFORMANCE",
                severity="INFO",
                confidence=confidence,
                metric="Movement Stamina & Quality",
                observed_value=f"Deterioration Score: {f_score} / 100",
                reference_value="< 30 (Stable threshold)",
                deviation="Minimal within-session drift",
                what_happened="Movement mechanics and repetition tempo remained exceptionally steady.",
                why="Your neuromuscular control and pacing matched the rhythm established in your early sets.",
                baseline_comparison="Repetition mechanics closely mirror your historical baseline range without premature fatigue collapse.",
                actionable_correction="Maintain this cadence and breathing rhythm through the rest of the workout.",
                priority_score=40
            ))

    # -------------------------------------------------------------------------
    # 2. BILATERAL SYMMETRY ANALYSIS
    # -------------------------------------------------------------------------
    sym_supported = is_symmetry_supported(exercise)
    if not sym_supported:
        # Explanatory insight for unilateral movements (e.g. Lunges)
        insights.append(CoachingInsight(
            category="SYMMETRY",
            severity="INFO",
            confidence="STRONG EVIDENCE",
            metric="Bilateral Symmetry",
            observed_value="Unilateral Execution",
            reference_value="N/A",
            deviation="N/A",
            what_happened="Bilateral symmetry analyzer is inactive for this exercise.",
            why=f"{exercise} is performed as a unilateral (single-leg/single-arm) movement rather than simultaneous bilateral movement.",
            baseline_comparison="Bilateral comparison is omitted for unilateral movement patterns.",
            actionable_correction="Focus on independent single-side stability, maintaining knee alignment directly over the ankle.",
            priority_score=30
        ))
    else:
        sym_res = get_symmetry_analysis(user_id=user_id, exercise=exercise, active_session_id=session_id)
        s_stats = sym_res.get("session_stats")
        if s_stats and s_stats.get("has_data"):
            avg_diff = s_stats["avg_diff"]
            l_val = s_stats["avg_left"]
            r_val = s_stats["avg_right"]
            status = s_stats["classification"]["status"]
            unit = sym_res.get("unit", "°")
            reps_seen = s_stats.get("valid_reps_count", 0)
            confidence = "STRONG EVIDENCE" if reps_seen >= 5 else "MODERATE EVIDENCE"

            if status == "High asymmetry":
                weaker_side = "Left" if l_val < r_val else "Right"
                stronger_side = "Right" if weaker_side == "Left" else "Left"

                insights.append(CoachingInsight(
                    category="SYMMETRY",
                    severity="HIGH",
                    confidence=confidence,
                    metric=f"{sym_res['metric_label']} Difference",
                    observed_value=f"Left: {l_val}{unit} | Right: {r_val}{unit} (Diff: {avg_diff}{unit})",
                    reference_value=f"≤ {sym_res.get('low_threshold', 6.0)}{unit} (Symmetrical)",
                    deviation=f"+{round(avg_diff - sym_res.get('low_threshold', 6.0), 1)}{unit} asymmetry",
                    what_happened=f"Noticeable movement asymmetry between your left and right sides ({avg_diff}{unit} difference).",
                    why=f"One side ({stronger_side}) is moving through a fuller range of motion than the other ({weaker_side}).",
                    baseline_comparison="This difference exceeds the standard symmetrical tolerance for this exercise.",
                    actionable_correction="Focus on pressing and extending evenly through both sides; avoid letting your dominant side lead the repetition.",
                    priority_score=80
                ))
            elif status == "Moderate asymmetry":
                insights.append(CoachingInsight(
                    category="SYMMETRY",
                    severity="MODERATE",
                    confidence=confidence,
                    metric=f"{sym_res['metric_label']} Difference",
                    observed_value=f"Diff: {avg_diff}{unit} (Left: {l_val}{unit}, Right: {r_val}{unit})",
                    reference_value=f"≤ {sym_res.get('low_threshold', 6.0)}{unit}",
                    deviation=f"+{round(avg_diff - sym_res.get('low_threshold', 6.0), 1)}{unit} difference",
                    what_happened=f"Moderate difference detected between left and right side movement ({avg_diff}{unit}).",
                    why="Mild lateral imbalance during peak flexion or extension.",
                    baseline_comparison="Slightly wider than balanced threshold, but within acceptable training tolerance.",
                    actionable_correction="Engage both sides symmetrically from the bottom of each repetition.",
                    priority_score=65
                ))

    # -------------------------------------------------------------------------
    # 3. PERSONAL MOVEMENT BASELINE ALIGNMENT
    # -------------------------------------------------------------------------
    fp = get_exercise_movement_fingerprint(user_id=user_id, exercise=exercise, active_session_id=session_id)
    if not fp.get("has_any_baseline"):
        insights.append(CoachingInsight(
            category="BASELINE",
            severity="INFO",
            confidence="LIMITED DATA",
            metric="Personal Movement Fingerprint",
            observed_value="Establishing Baseline",
            reference_value="≥ 5 historical reps required",
            deviation="N/A",
            what_happened="Your personal movement baseline is currently being established.",
            why="The system requires at least 5 completed repetitions across sessions to establish your individual movement fingerprint.",
            baseline_comparison="No historical baseline range available yet.",
            actionable_correction="Complete this workout to establish your personalized depth and pacing reference.",
            priority_score=35
        ))
    else:
        # Check primary metric baseline
        primary_metric_key = "knee_angle" if exercise == "Squats" else ("front_knee_angle" if exercise == "Lunges" else "elbow_angle")
        base = fp.get("baselines", {}).get(primary_metric_key, {})
        curr_session_info = fp.get("current_session", {}).get(primary_metric_key)

        if base.get("has_baseline") and curr_session_info:
            c_avg = curr_session_info["average"]
            b_mean = base["mean"]
            b_std = base["std"]
            z = curr_session_info["comparison"]["z_score"]
            status_text = curr_session_info["comparison"]["status"]
            interp = curr_session_info["comparison"]["interpretation"]
            unit = base.get("unit", "°")
            confidence = "STRONG EVIDENCE" if base["count"] >= 15 else "MODERATE EVIDENCE"

            if abs(z) >= 2.0:
                diff_val = round(c_avg - b_mean, 1)
                is_shallower = (diff_val > 0 and exercise != "Shoulder Press") or (diff_val < 0 and exercise == "Shoulder Press")
                direction_word = "shallower" if is_shallower else "deeper"

                insights.append(CoachingInsight(
                    category="BASELINE",
                    severity="MODERATE",
                    confidence=confidence,
                    metric=base["label"],
                    observed_value=f"{c_avg}{unit}",
                    reference_value=f"{b_mean}{unit} (Range: {base['display_range']})",
                    deviation=f"{'+' if diff_val > 0 else ''}{diff_val}{unit} (z = {z:.1f})",
                    what_happened=f"Your movement depth is noticeably {direction_word} than your personal baseline average.",
                    why=f"Recent average of {c_avg}{unit} differs by {abs(diff_val)}{unit} from your historical mean ({b_mean}{unit}).",
                    baseline_comparison=f"Computed from {base['count']} historical repetitions ({base['display_range']}).",
                    actionable_correction=f"Aim to return to your normal range ({base['display_range']}) on the upcoming set.",
                    priority_score=70
                ))
            elif abs(z) <= 1.0:
                insights.append(CoachingInsight(
                    category="BASELINE",
                    severity="INFO",
                    confidence=confidence,
                    metric=base["label"],
                    observed_value=f"{c_avg}{unit}",
                    reference_value=base["display_range"],
                    deviation=f"z = {z:.1f} (Optimal)",
                    what_happened="Movement mechanics precisely match your established personal baseline.",
                    why=f"Your current depth ({c_avg}{unit}) falls squarely within your historical baseline range ({base['display_range']}).",
                    baseline_comparison=f"Consistent with your baseline established across {base['count']} repetitions.",
                    actionable_correction="Continue with this exact depth and range of motion.",
                    priority_score=45
                ))

    # -------------------------------------------------------------------------
    # 4. REAL-TIME FORM & ALIGNMENT ISSUES
    # -------------------------------------------------------------------------
    if live_metrics:
        # Exercise specific form checks
        if exercise == "Squats":
            back = live_metrics.get("back_angle")
            depth = live_metrics.get("depth_status")
            if isinstance(back, (int, float)) and back < 125 and back > 45:
                insights.append(CoachingInsight(
                    category="FORM",
                    severity="MODERATE",
                    confidence="STRONG EVIDENCE",
                    metric="Back Inclination Angle",
                    observed_value=f"{round(back, 1)}°",
                    reference_value="≥ 135.0° (Upright Torso)",
                    deviation=f"-{round(135.0 - back, 1)}° excessive lean",
                    what_happened="Excessive forward torso lean detected during the squat.",
                    why="Torso angle dropped below 130°, transferring extra mechanical leverage to the lower back.",
                    baseline_comparison="Noticeably more pitched forward than upright reference posture.",
                    actionable_correction="Keep your chest lifted and eyes forward; drive upward through the hips and heels.",
                    priority_score=60
                ))
            elif depth == "TOO HIGH":
                insights.append(CoachingInsight(
                    category="FORM",
                    severity="LOW",
                    confidence="STRONG EVIDENCE",
                    metric="Squat Depth",
                    observed_value=f"{live_metrics.get('knee_angle', 0)}°",
                    reference_value="≤ 90.0° (Parallel Depth)",
                    deviation="Above parallel",
                    what_happened="Knee flexion stopped above parallel depth.",
                    why="Knees did not reach 90° flexion before ascending.",
                    baseline_comparison="Shallower than optimal range of motion.",
                    actionable_correction="Descend until your thighs are parallel to the floor before standing.",
                    priority_score=55
                ))

        elif exercise == "Push-ups":
            hip = live_metrics.get("hip_status")
            align = live_metrics.get("body_alignment")
            if hip == "SAGGING" or align == "Poor Form":
                insights.append(CoachingInsight(
                    category="FORM",
                    severity="MODERATE",
                    confidence="STRONG EVIDENCE",
                    metric="Hip & Torso Alignment",
                    observed_value="Hips Sagging",
                    reference_value="Straight Plank Alignment",
                    deviation="Pelvic anterior drop",
                    what_happened="Core and hips are sagging toward the floor.",
                    why="Lack of abdominal and glute bracing allows the lumbar spine to extend downward.",
                    baseline_comparison="Diverges from neutral straight-line plank position.",
                    actionable_correction="Squeeze your glutes and brace your core to keep shoulders, hips, and ankles aligned.",
                    priority_score=60
                ))
            elif hip == "PIKED UP":
                insights.append(CoachingInsight(
                    category="FORM",
                    severity="LOW",
                    confidence="STRONG EVIDENCE",
                    metric="Hip Alignment",
                    observed_value="Hips Piked Up",
                    reference_value="Neutral Line",
                    deviation="Excessive hip elevation",
                    what_happened="Hips are raised higher than shoulder height.",
                    why="Piking shifts weight away from the chest onto the shoulders.",
                    baseline_comparison="Above flat plank reference line.",
                    actionable_correction="Lower your hips until your body forms a flat, continuous diagonal line.",
                    priority_score=55
                ))

        elif exercise == "Biceps Curls (Dumbbell)":
            swing = live_metrics.get("swing_status")
            drift = live_metrics.get("shoulder_status")
            if swing == "SWINGING":
                insights.append(CoachingInsight(
                    category="FORM",
                    severity="MODERATE",
                    confidence="STRONG EVIDENCE",
                    metric="Torso Swing Dynamics",
                    observed_value="Torso Sway Detected",
                    reference_value="Stationary Torso",
                    deviation="Momentum-assisted curl",
                    what_happened="Torso swinging detected to initiate dumbbell elevation.",
                    why="Using body momentum unloads the biceps during the critical initial concentric phase.",
                    baseline_comparison="Movement differs from stationary elbow-hinge reference.",
                    actionable_correction="Pin your elbows directly by your ribs and eliminate torso momentum.",
                    priority_score=60
                ))
            elif drift == "ELBOW DRIFTING":
                insights.append(CoachingInsight(
                    category="FORM",
                    severity="LOW",
                    confidence="STRONG EVIDENCE",
                    metric="Elbow Position",
                    observed_value="Elbow Flaring/Drifting",
                    reference_value="Elbows Tucked",
                    deviation="Anterior elbow migration",
                    what_happened="Elbows are drifting forward and outward.",
                    why="Shoulders are assisting in lifting the weight.",
                    baseline_comparison="Deviates from strict elbow isolation.",
                    actionable_correction="Lock your upper arm vertically against your ribcage throughout the movement.",
                    priority_score=55
                ))

        elif exercise == "Shoulder Press":
            arch = live_metrics.get("back_arch_status")
            if arch == "Excessive Arch":
                insights.append(CoachingInsight(
                    category="FORM",
                    severity="MODERATE",
                    confidence="STRONG EVIDENCE",
                    metric="Lumbar Arch",
                    observed_value="Excessive Arch",
                    reference_value="Neutral Spine",
                    deviation="Lumbar hyperextension",
                    what_happened="Excessive backward arching in the lower back during overhead press.",
                    why="Arching backward attempts to engage the upper chest rather than pure anterior deltoids.",
                    baseline_comparison="Deviates from upright vertical pressing path.",
                    actionable_correction="Brace your abdominal wall and glutes firmly before pressing overhead.",
                    priority_score=60
                ))

        elif exercise == "Lunges":
            balance = live_metrics.get("balance_status")
            if balance == "OFF BALANCE":
                insights.append(CoachingInsight(
                    category="FORM",
                    severity="LOW",
                    confidence="STRONG EVIDENCE",
                    metric="Lateral Stability",
                    observed_value="Lateral Wobble Detected",
                    reference_value="Stable Vertical Axis",
                    deviation="Center of mass sway",
                    what_happened="Lateral instability detected during the lunge step.",
                    why="Front foot placement is too narrow, narrowing the base of support.",
                    baseline_comparison="Reduced stability compared to normal balanced stance.",
                    actionable_correction="Step forward on 'railroad tracks' rather than a tightrope, keeping feet hip-width apart.",
                    priority_score=55
                ))

    # -------------------------------------------------------------------------
    # 5. ADAPTIVE WORKOUT RECOMMENDATION EXPLANATION
    # -------------------------------------------------------------------------
    adaptive_res = evaluate_workout_adaptation(
        user_id=user_id,
        exercise=exercise,
        current_sets=current_sets,
        current_reps=current_reps,
        session_id=session_id
    )

    if adaptive_res.get("is_ready"):
        rec_type = adaptive_res["recommendation"]
        r_score = adaptive_res["readiness_score"]
        trend = adaptive_res["performance_trend"]
        rec_sets = adaptive_res["recommended_sets"]
        rec_reps = adaptive_res["recommended_reps"]

        if rec_type == "INCREASE DIFFICULTY":
            insights.append(CoachingInsight(
                category="WORKOUT_RECOMMENDATION",
                severity="INFO",
                confidence="STRONG EVIDENCE",
                metric="Adaptive Readiness Score",
                observed_value=f"{r_score} / 100 (Trend: {trend})",
                reference_value=f"{current_sets} sets × {current_reps} reps",
                deviation=f"Progression: {rec_sets} sets × {rec_reps} reps",
                what_happened=f"Recommended slight progression to {rec_sets} sets × {rec_reps} reps.",
                why=f"High movement readiness ({r_score}/100) and consistent multi-session performance with low fatigue deterioration.",
                baseline_comparison="Movement range and consistency exceed or match personal baseline standards.",
                actionable_correction=f"Apply recommendation to increment volume to {rec_sets} × {rec_reps} on your next session.",
                priority_score=50
            ))
        elif rec_type == "DECREASE DIFFICULTY":
            insights.append(CoachingInsight(
                category="WORKOUT_RECOMMENDATION",
                severity="MODERATE",
                confidence="STRONG EVIDENCE",
                metric="Adaptive Readiness Score",
                observed_value=f"{r_score} / 100 (Trend: {trend})",
                reference_value=f"{current_sets} sets × {current_reps} reps",
                deviation=f"Reduction: {rec_sets} sets × {rec_reps} reps",
                what_happened=f"Recommended reducing difficulty to {rec_sets} sets × {rec_reps} reps.",
                why=f"Readiness score ({r_score}/100) reflects cumulative movement deterioration and slower repetition pacing.",
                baseline_comparison="Recent reps showed consistent loss of depth and pacing compared to baseline.",
                actionable_correction=f"Dial back target to {rec_sets} × {rec_reps} to restore clean, uncompromised form.",
                priority_score=75
            ))
        elif rec_type == "MAINTAIN DIFFICULTY + REST EMPHASIS":
            insights.append(CoachingInsight(
                category="WORKOUT_RECOMMENDATION",
                severity="LOW",
                confidence="STRONG EVIDENCE",
                metric="Adaptive Rest Guidance",
                observed_value=f"{r_score} / 100",
                reference_value=f"{current_sets} × {current_reps}",
                deviation="Volume maintained; inter-set rest increased",
                what_happened="Recommended maintaining current sets/reps with emphasis on extended recovery intervals.",
                why="Movement mechanics are solid, but mild within-session fatigue was detected in recent reps.",
                baseline_comparison="Core form matches baseline, but pacing slowed slightly toward set completion.",
                actionable_correction="Add 30–60 seconds of rest between sets to sustain execution quality.",
                priority_score=52
            ))
        else:
            insights.append(CoachingInsight(
                category="WORKOUT_RECOMMENDATION",
                severity="INFO",
                confidence="STRONG EVIDENCE",
                metric="Adaptive Workout Recommendation",
                observed_value=f"{r_score} / 100 (Stable)",
                reference_value=f"{current_sets} × {current_reps}",
                deviation="Maintain exact settings",
                what_happened=f"Recommended maintaining {current_sets} sets × {current_reps} reps.",
                why="Movement consistency and pacing are stable across workouts, solidifying current volume.",
                baseline_comparison="Operating right in your established baseline groove.",
                actionable_correction="Keep current sets and reps unchanged for this session.",
                priority_score=42
            ))

    # -------------------------------------------------------------------------
    # 6. PRIORITIZATION & DEDUPLICATION
    # -------------------------------------------------------------------------
    # Sort insights strictly by priority_score descending
    insights.sort(key=lambda x: x.priority_score, reverse=True)

    # Deduplicate by metric / category to prevent redundant messaging
    seen_metrics = set()
    unique_insights: List[CoachingInsight] = []

    for ins in insights:
        key = f"{ins.category}_{ins.metric}"
        if key not in seen_metrics:
            seen_metrics.add(key)
            unique_insights.append(ins)
        if len(unique_insights) >= max_insights:
            break

    # If no high-priority issue detected, ensure at least one informative insight is present
    if not unique_insights:
        unique_insights.append(CoachingInsight(
            category="PERFORMANCE",
            severity="INFO",
            confidence="LIMITED DATA",
            metric="Overall Movement Quality",
            observed_value="Tracking in progress",
            reference_value="Optimal execution",
            deviation="None detected",
            what_happened="Movement tracking active; no critical form anomalies detected.",
            why="Joint coordinates and repetition signals are operating within expected geometric parameters.",
            baseline_comparison="Continuing to record repetitions to refine personalized baselines.",
            actionable_correction="Perform each repetition with controlled tempo and full range of motion.",
            priority_score=10
        ))

    return [asdict(i) for i in unique_insights]
