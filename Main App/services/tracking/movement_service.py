import time
from typing import Dict, Any, Optional, List
from services.persistence.movement_repository import record_measurements_batch
from services.persistence.movement_replay_repository import record_rep_trajectory


class MovementService:
    """
    Stateful service that tracks live repetition tempos, peak joint angles,
    and extracts exercise-aware movement measurements for database persistence.
    """
    def __init__(self):
        self.last_rep_count = 0
        self.rep_start_time = 0.0
        self.current_exercise: Optional[str] = None
        self.active_session_id: Optional[str] = None

        # Peak angle accumulators during current rep
        self.min_angle_accumulator: Optional[float] = None
        self.max_angle_accumulator: Optional[float] = None
        self.secondary_angle_accumulator: Optional[float] = None

        # Bilateral symmetry accumulators
        self.left_angle_accumulator: Optional[float] = None
        self.right_angle_accumulator: Optional[float] = None
        self.both_sides_seen: bool = False

        # In-memory frame trajectory collection during active rep
        self.current_rep_frames: List[Dict[str, Any]] = []

    def reset(self, exercise: Optional[str] = None, session_id: Optional[str] = None) -> None:
        """Resets tracker for a new exercise or workout session."""
        self.last_rep_count = 0
        self.rep_start_time = time.time()
        self.current_exercise = exercise
        self.active_session_id = session_id
        self._reset_accumulators()

    def _reset_accumulators(self) -> None:
        self.min_angle_accumulator = None
        self.max_angle_accumulator = None
        self.secondary_angle_accumulator = None
        self.left_angle_accumulator = None
        self.right_angle_accumulator = None
        self.both_sides_seen = False
        self.current_rep_frames = []

    def process_frame_metrics(
        self,
        exercise: str,
        metrics: Dict[str, Any],
        user_id: int,
        session_id: Optional[str]
    ) -> None:
        """
        Processes frame metrics from video processor.
        Detects repetition completions, computes duration (tempo) and peak angles,
        and persists movement measurements to the repository.
        """
        if not session_id or not user_id:
            return

        now = time.time()

        # If exercise changed or uninitialized
        if self.current_exercise != exercise or self.active_session_id != session_id:
            self.reset(exercise=exercise, session_id=session_id)

        if self.rep_start_time == 0.0:
            self.rep_start_time = now

        current_reps = metrics.get("reps", 0)
        if current_reps is None:
            current_reps = 0

        # Sample and track live angles
        both_vis = metrics.get("both_sides_visible", False)

        if exercise == "Squats":
            knee = metrics.get("knee_angle")
            back = metrics.get("back_angle")
            left_k = metrics.get("left_knee_angle")
            right_k = metrics.get("right_knee_angle")

            if knee is not None:
                self.min_angle_accumulator = (
                    knee if self.min_angle_accumulator is None
                    else min(self.min_angle_accumulator, knee)
                )
            if back is not None:
                self.secondary_angle_accumulator = (
                    back if self.secondary_angle_accumulator is None
                    else min(self.secondary_angle_accumulator, back)
                )

            if left_k is not None and right_k is not None and both_vis:
                self.left_angle_accumulator = (
                    left_k if self.left_angle_accumulator is None
                    else min(self.left_angle_accumulator, left_k)
                )
                self.right_angle_accumulator = (
                    right_k if self.right_angle_accumulator is None
                    else min(self.right_angle_accumulator, right_k)
                )
                self.both_sides_seen = True

        elif exercise == "Push-ups":
            elbow = metrics.get("elbow_angle")
            left_e = metrics.get("left_elbow_angle")
            right_e = metrics.get("right_elbow_angle")

            if elbow is not None:
                self.min_angle_accumulator = (
                    elbow if self.min_angle_accumulator is None
                    else min(self.min_angle_accumulator, elbow)
                )

            if left_e is not None and right_e is not None and both_vis:
                self.left_angle_accumulator = (
                    left_e if self.left_angle_accumulator is None
                    else min(self.left_angle_accumulator, left_e)
                )
                self.right_angle_accumulator = (
                    right_e if self.right_angle_accumulator is None
                    else min(self.right_angle_accumulator, right_e)
                )
                self.both_sides_seen = True

        elif exercise == "Biceps Curls (Dumbbell)":
            elbow = metrics.get("elbow_angle")
            left_e = metrics.get("left_elbow_angle")
            right_e = metrics.get("right_elbow_angle")

            if elbow is not None:
                self.min_angle_accumulator = (
                    elbow if self.min_angle_accumulator is None
                    else min(self.min_angle_accumulator, elbow)
                )

            if left_e is not None and right_e is not None and both_vis:
                self.left_angle_accumulator = (
                    left_e if self.left_angle_accumulator is None
                    else min(self.left_angle_accumulator, left_e)
                )
                self.right_angle_accumulator = (
                    right_e if self.right_angle_accumulator is None
                    else min(self.right_angle_accumulator, right_e)
                )
                self.both_sides_seen = True

        elif exercise == "Shoulder Press":
            elbow = metrics.get("elbow_angle")
            left_e = metrics.get("left_elbow_angle")
            right_e = metrics.get("right_elbow_angle")

            if elbow is not None:
                self.max_angle_accumulator = (
                    elbow if self.max_angle_accumulator is None
                    else max(self.max_angle_accumulator, elbow)
                )

            if left_e is not None and right_e is not None and both_vis:
                self.left_angle_accumulator = (
                    left_e if self.left_angle_accumulator is None
                    else max(self.left_angle_accumulator, left_e)
                )
                self.right_angle_accumulator = (
                    right_e if self.right_angle_accumulator is None
                    else max(self.right_angle_accumulator, right_e)
                )
                self.both_sides_seen = True

        elif exercise == "Lunges":
            front_knee = metrics.get("front_knee_angle")
            torso = metrics.get("torso_angle")
            if front_knee is not None:
                self.min_angle_accumulator = (
                    front_knee if self.min_angle_accumulator is None
                    else min(self.min_angle_accumulator, front_knee)
                )
            if torso is not None:
                self.secondary_angle_accumulator = (
                    torso if self.secondary_angle_accumulator is None
                    else min(self.secondary_angle_accumulator, torso)
                )

        # Sample frame observation for trajectory replay
        primary_val = (
            metrics.get("knee_angle") if exercise == "Squats"
            else (metrics.get("front_knee_angle") if exercise == "Lunges"
            else metrics.get("elbow_angle"))
        )
        if primary_val is not None:
            sec_val = metrics.get("back_angle") if exercise == "Squats" else metrics.get("torso_angle")
            l_val = metrics.get("left_knee_angle") if exercise == "Squats" else metrics.get("left_elbow_angle")
            r_val = metrics.get("right_knee_angle") if exercise == "Squats" else metrics.get("right_elbow_angle")
            status_val = (
                metrics.get("depth_status") if exercise == "Squats"
                else (metrics.get("hip_status") if exercise == "Push-ups"
                else (metrics.get("swing_status") if exercise == "Biceps Curls (Dumbbell)"
                else (metrics.get("extension_status") if exercise == "Shoulder Press"
                else metrics.get("balance_status"))))
            )
            self.current_rep_frames.append({
                "time": now,
                "primary_angle": float(primary_val),
                "secondary_angle": float(sec_val) if sec_val is not None else None,
                "left_angle": float(l_val) if l_val is not None else None,
                "right_angle": float(r_val) if r_val is not None else None,
                "status_note": str(status_val) if status_val is not None else ""
            })

        # Repetition boundary detection
        if current_reps > self.last_rep_count:
            reps_completed = current_reps - self.last_rep_count
            rep_duration = max(0.5, round(now - self.rep_start_time, 2))

            records = []

            # 1. Repetition tempo/duration
            records.append({
                "user_id": user_id,
                "session_id": session_id,
                "exercise": exercise,
                "metric": "rep_duration",
                "value": rep_duration,
                "rep_index": current_reps
            })

            # 2. Exercise-specific peak measurements
            if exercise == "Squats":
                val = self.min_angle_accumulator if self.min_angle_accumulator is not None else metrics.get("knee_angle", 0)
                records.append({
                    "user_id": user_id,
                    "session_id": session_id,
                    "exercise": exercise,
                    "metric": "knee_angle",
                    "value": val,
                    "rep_index": current_reps
                })
                if self.secondary_angle_accumulator is not None:
                    records.append({
                        "user_id": user_id,
                        "session_id": session_id,
                        "exercise": exercise,
                        "metric": "back_angle",
                        "value": self.secondary_angle_accumulator,
                        "rep_index": current_reps
                    })

            elif exercise == "Push-ups":
                val = self.min_angle_accumulator if self.min_angle_accumulator is not None else metrics.get("elbow_angle", 0)
                records.append({
                    "user_id": user_id,
                    "session_id": session_id,
                    "exercise": exercise,
                    "metric": "elbow_angle",
                    "value": val,
                    "rep_index": current_reps
                })

            elif exercise == "Biceps Curls (Dumbbell)":
                val = self.min_angle_accumulator if self.min_angle_accumulator is not None else metrics.get("elbow_angle", 0)
                records.append({
                    "user_id": user_id,
                    "session_id": session_id,
                    "exercise": exercise,
                    "metric": "elbow_angle",
                    "value": val,
                    "rep_index": current_reps
                })

            elif exercise == "Shoulder Press":
                val = self.max_angle_accumulator if self.max_angle_accumulator is not None else metrics.get("elbow_angle", 0)
                records.append({
                    "user_id": user_id,
                    "session_id": session_id,
                    "exercise": exercise,
                    "metric": "elbow_angle",
                    "value": val,
                    "rep_index": current_reps
                })

            elif exercise == "Lunges":
                val = self.min_angle_accumulator if self.min_angle_accumulator is not None else metrics.get("front_knee_angle", 0)
                records.append({
                    "user_id": user_id,
                    "session_id": session_id,
                    "exercise": exercise,
                    "metric": "front_knee_angle",
                    "value": val,
                    "rep_index": current_reps
                })
                if self.secondary_angle_accumulator is not None:
                    records.append({
                        "user_id": user_id,
                        "session_id": session_id,
                        "exercise": exercise,
                        "metric": "torso_angle",
                        "value": self.secondary_angle_accumulator,
                        "rep_index": current_reps
                    })

            # 3. Bilateral Symmetry measurement (when both sides were validly visible during rep)
            if (
                self.both_sides_seen
                and self.left_angle_accumulator is not None
                and self.right_angle_accumulator is not None
                and exercise != "Lunges"
            ):
                l_val = round(float(self.left_angle_accumulator), 1)
                r_val = round(float(self.right_angle_accumulator), 1)
                diff_val = round(abs(l_val - r_val), 1)
                sym_metric = "knee_angle" if exercise == "Squats" else "elbow_angle"

                records.append({
                    "user_id": user_id,
                    "session_id": session_id,
                    "exercise": exercise,
                    "metric": f"{sym_metric}_diff",
                    "value": diff_val,
                    "rep_index": current_reps,
                    "left_val": l_val,
                    "right_val": r_val,
                })

            record_measurements_batch(records)

            # Persist 5-phase normalized trajectory for movement replay
            if self.current_rep_frames:
                n_frames = len(self.current_rep_frames)
                if n_frames >= 2:
                    if exercise == "Shoulder Press":
                        peak_idx = max(range(n_frames), key=lambda i: self.current_rep_frames[i]["primary_angle"])
                    else:
                        peak_idx = min(range(n_frames), key=lambda i: self.current_rep_frames[i]["primary_angle"])

                    # 5-phase indices: 0%, 25%, 50% (inflection/peak), 75%, 100%
                    phase_specs = [
                        (0, 0),
                        (25, max(0, int(0.5 * peak_idx))),
                        (50, peak_idx),
                        (75, min(n_frames - 1, int(peak_idx + 0.5 * (n_frames - 1 - peak_idx)))),
                        (100, n_frames - 1)
                    ]

                    phase_points = []
                    for pct, idx in phase_specs:
                        f = self.current_rep_frames[min(idx, n_frames - 1)]
                        phase_points.append({
                            "phase_pct": pct,
                            "primary_angle": f["primary_angle"],
                            "secondary_angle": f["secondary_angle"],
                            "left_angle": f["left_angle"],
                            "right_angle": f["right_angle"],
                            "status_note": f["status_note"]
                        })

                    record_rep_trajectory(
                        user_id=user_id,
                        session_id=session_id,
                        exercise=exercise,
                        rep_index=current_reps,
                        phase_points=phase_points
                    )

            self.last_rep_count = current_reps
            self.rep_start_time = now
            self._reset_accumulators()


# Fallback instance only used outside an active Streamlit ScriptRunContext
_fallback_movement_service: Optional[MovementService] = None


def _has_streamlit_context() -> bool:
    """Returns True when running inside an active Streamlit ScriptRunContext."""
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx
        return get_script_run_ctx() is not None
    except ImportError:
        try:
            from streamlit.runtime.scriptrunner_utils.script_run_context import get_script_run_ctx
            return get_script_run_ctx() is not None
        except Exception:
            return False
    except Exception:
        return False


def get_movement_service() -> MovementService:
    """
    Returns a Streamlit-session-scoped MovementService instance stored in
    st.session_state so movement buffers and tracking state are isolated per
    user session. Falls back to a local instance outside Streamlit contexts.
    """
    if _has_streamlit_context():
        try:
            import streamlit as st
            svc = st.session_state.get("movement_service")
            if not isinstance(svc, MovementService):
                svc = MovementService()
                st.session_state["movement_service"] = svc
            return svc
        except Exception:
            pass

    global _fallback_movement_service
    if _fallback_movement_service is None:
        _fallback_movement_service = MovementService()
    return _fallback_movement_service
