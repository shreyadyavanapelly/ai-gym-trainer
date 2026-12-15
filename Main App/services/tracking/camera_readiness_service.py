from collections import deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple


# ==============================================================================
# CONFIGURATION & THRESHOLDS (Centralized, deterministic CV input-quality)
# ==============================================================================

# Landmark visibility threshold aligned with exercise detectors (MIN_VISIBILITY = 0.7)
LANDMARK_VISIBILITY_THRESHOLD = 0.70
LOW_VISIBILITY_THRESHOLD = 0.45

# Normalized frame boundaries [0.0, 1.0]
FRAME_EDGE_MARGIN = 0.04
FRAME_HARD_MIN = 0.0
FRAME_HARD_MAX = 1.0

# Framing span thresholds (normalized image coordinates)
FRAMING_BOUNDS: Dict[str, Dict[str, float]] = {
    "full_body_vertical": {
        "min_span": 0.35,        # Too far below this
        "ideal_min_span": 0.42,  # Slightly far between min_span and ideal_min_span
        "ideal_max_span": 0.86,  # Slightly close between ideal_max_span and max_span
        "max_span": 0.90,        # Too close above this
    },
    "full_body_horizontal": {
        "min_span": 0.30,
        "ideal_min_span": 0.38,
        "ideal_max_span": 0.88,
        "max_span": 0.92,
    },
    "upper_body": {
        "min_span": 0.18,
        "ideal_min_span": 0.25,
        "ideal_max_span": 0.80,
        "max_span": 0.86,
    },
}

# Readiness score weights (sum = 1.00)
SCORE_WEIGHTS = {
    "visibility": 0.40,
    "coverage": 0.30,
    "framing": 0.20,
    "confidence": 0.10,
}

# Readiness interpretation thresholds (0 - 100)
SCORE_READY_MIN = 80
SCORE_ALMOST_READY_MIN = 60

# Rolling temporal stability window configuration (in memory)
STABILITY_WINDOW_SIZE = 10
MIN_STABILITY_FRAMES = 6
READY_FRAME_RATIO_THRESHOLD = 0.70
NO_POSE_DROPOUT_TOLERANCE = 3

# MediaPipe Pose Landmark Indices
LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12
LEFT_ELBOW = 13
RIGHT_ELBOW = 14
LEFT_WRIST = 15
RIGHT_WRIST = 16
LEFT_HIP = 23
RIGHT_HIP = 24
LEFT_KNEE = 25
RIGHT_KNEE = 26
LEFT_ANKLE = 27
RIGHT_ANKLE = 28

LANDMARK_NAMES: Dict[int, str] = {
    LEFT_SHOULDER: "left shoulder",
    RIGHT_SHOULDER: "right shoulder",
    LEFT_ELBOW: "left elbow",
    RIGHT_ELBOW: "right elbow",
    LEFT_WRIST: "left wrist",
    RIGHT_WRIST: "right wrist",
    LEFT_HIP: "left hip",
    RIGHT_HIP: "right hip",
    LEFT_KNEE: "left knee",
    RIGHT_KNEE: "right knee",
    LEFT_ANKLE: "left ankle",
    RIGHT_ANKLE: "right ankle",
}

# Exercise-specific landmark specifications derived from existing detectors
EXERCISE_LANDMARK_SPECS: Dict[str, Dict[str, Any]] = {
    "Squats": {
        "mode": "bilateral",
        "required": [
            LEFT_SHOULDER, RIGHT_SHOULDER,
            LEFT_HIP, RIGHT_HIP,
            LEFT_KNEE, RIGHT_KNEE,
            LEFT_ANKLE, RIGHT_ANKLE,
        ],
        "advisory": [],
        "framing_profile": "full_body_vertical",
    },
    "Push-ups": {
        "mode": "side_chain",
        "left_chain": [LEFT_SHOULDER, LEFT_ELBOW, LEFT_WRIST, LEFT_HIP, LEFT_ANKLE],
        "right_chain": [RIGHT_SHOULDER, RIGHT_ELBOW, RIGHT_WRIST, RIGHT_HIP, RIGHT_ANKLE],
        "advisory": [],
        "framing_profile": "full_body_horizontal",
    },
    "Biceps Curls (Dumbbell)": {
        "mode": "bilateral",
        "required": [
            LEFT_SHOULDER, RIGHT_SHOULDER,
            LEFT_ELBOW, RIGHT_ELBOW,
            LEFT_WRIST, RIGHT_WRIST,
        ],
        "advisory": [LEFT_HIP, RIGHT_HIP],
        "framing_profile": "upper_body",
    },
    "Shoulder Press": {
        "mode": "bilateral",
        "required": [
            LEFT_SHOULDER, RIGHT_SHOULDER,
            LEFT_ELBOW, RIGHT_ELBOW,
            LEFT_WRIST, RIGHT_WRIST,
        ],
        "advisory": [LEFT_HIP, RIGHT_HIP],
        "framing_profile": "upper_body",
    },
    "Lunges": {
        "mode": "bilateral",
        "required": [
            LEFT_SHOULDER, RIGHT_SHOULDER,
            LEFT_HIP, RIGHT_HIP,
            LEFT_KNEE, RIGHT_KNEE,
            LEFT_ANKLE, RIGHT_ANKLE,
        ],
        "advisory": [],
        "framing_profile": "full_body_vertical",
    },
}


@dataclass
class CameraReadinessResult:
    """Deterministic computer-vision input-quality and pose-readiness result."""
    ready: bool
    score: int
    raw_score: int
    status: str  # "READY", "ALMOST READY", "NOT READY", "WAITING", "CHECKING"
    state_label: str
    body_visible: bool
    required_landmarks_visible: int
    total_required_landmarks: int
    min_required_visibility: float
    avg_required_visibility: float
    pose_confidence: float
    camera_distance_status: str  # "Good framing", "Too close", "Too far", "Unknown"
    framing_status: str          # "GOOD", "TOO_CLOSE", "TOO_FAR", "OUT_OF_FRAME", "NO_POSE"
    visibility_status: str       # "GOOD", "PARTIAL", "LOW", "NONE"
    exercise: str
    warnings: List[str] = field(default_factory=list)
    recommendations: List[str] = field(default_factory=list)
    checks: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    window_count: int = 0
    window_size: int = STABILITY_WINDOW_SIZE
    is_stable: bool = False


@dataclass
class _FrameObservation:
    """Internal lightweight observation stored in the rolling window."""
    raw_score: int
    raw_ready: bool
    pose_detected: bool
    framing_status: str
    confidence: float


class CameraReadinessService:
    """
    Deterministic, stateful evaluator that checks whether webcam framing and
    MediaPipe pose landmark visibility are reliable enough to track an exercise.
    """

    def __init__(
        self,
        window_size: int = STABILITY_WINDOW_SIZE,
        min_stability_frames: int = MIN_STABILITY_FRAMES,
    ) -> None:
        self.window_size = max(5, int(window_size))
        self.min_stability_frames = max(1, min(int(min_stability_frames), self.window_size))
        self._current_exercise: Optional[str] = None
        self._window: Deque[_FrameObservation] = deque(maxlen=self.window_size)
        self._consecutive_no_pose: int = 0
        self._last_valid_result: Optional[CameraReadinessResult] = None

    def reset(self, exercise: Optional[str] = None) -> None:
        """Clears the rolling readiness window in memory."""
        self._window.clear()
        self._consecutive_no_pose = 0
        self._last_valid_result = None
        if exercise is not None:
            self._current_exercise = exercise

    def evaluate(
        self,
        landmarks: Optional[Sequence[Any]],
        exercise: str,
    ) -> CameraReadinessResult:
        """
        Evaluates pose readiness for the selected exercise on the current frame
        and smooths the decision using the in-memory rolling window.
        """
        if exercise != self._current_exercise:
            self.reset(exercise=exercise)

        spec = EXERCISE_LANDMARK_SPECS.get(exercise, EXERCISE_LANDMARK_SPECS["Squats"])

        if not landmarks or len(landmarks) <= RIGHT_ANKLE:
            return self._handle_no_pose(exercise, spec)

        self._consecutive_no_pose = 0
        required_indices = self._select_required_indices(landmarks, spec)
        advisory_indices: List[int] = spec.get("advisory", [])

        total_required = len(required_indices)
        vis_values: List[float] = []
        conf_values: List[float] = []
        visible_count = 0
        out_of_frame_indices: List[int] = []
        edge_clipped_indices: List[int] = []
        low_vis_indices: List[int] = []
        in_frame_coords: List[Tuple[float, float]] = []

        for idx in required_indices:
            lm = landmarks[idx]
            x = self._safe_float(getattr(lm, "x", None), -1.0)
            y = self._safe_float(getattr(lm, "y", None), -1.0)
            vis = self._clamp01(getattr(lm, "visibility", 0.0))
            pres = self._clamp01(getattr(lm, "presence", vis))

            vis_values.append(vis)
            conf_values.append(0.6 * vis + 0.4 * pres)

            is_inside_hard = (FRAME_HARD_MIN <= x <= FRAME_HARD_MAX) and (FRAME_HARD_MIN <= y <= FRAME_HARD_MAX)
            is_inside_margin = (
                FRAME_EDGE_MARGIN <= x <= (1.0 - FRAME_EDGE_MARGIN)
                and FRAME_EDGE_MARGIN <= y <= (1.0 - FRAME_EDGE_MARGIN)
            )

            if not is_inside_hard:
                out_of_frame_indices.append(idx)
            elif not is_inside_margin:
                edge_clipped_indices.append(idx)

            if is_inside_hard:
                in_frame_coords.append((x, y))

            if is_inside_hard and vis >= LANDMARK_VISIBILITY_THRESHOLD:
                visible_count += 1
            else:
                low_vis_indices.append(idx)

        avg_vis = sum(vis_values) / total_required if total_required else 0.0
        min_vis = min(vis_values) if vis_values else 0.0
        pose_confidence = sum(conf_values) / total_required if total_required else 0.0
        coverage_ratio = visible_count / total_required if total_required else 0.0
        body_visible = coverage_ratio >= 0.50 and avg_vis >= 0.50

        # Visibility classification
        if coverage_ratio >= 1.0 and min_vis >= LANDMARK_VISIBILITY_THRESHOLD:
            visibility_status = "GOOD"
        elif body_visible:
            visibility_status = "PARTIAL"
        else:
            visibility_status = "LOW"

        # Framing / relative camera distance assessment
        framing_status, camera_distance_status, framing_score = self._evaluate_framing(
            in_frame_coords=in_frame_coords,
            out_of_frame_indices=out_of_frame_indices,
            edge_clipped_indices=edge_clipped_indices,
            framing_profile=spec["framing_profile"],
            coverage_ratio=coverage_ratio,
        )

        # Component scores (0-100 transparent weighted sum)
        vis_component = self._compute_visibility_component(avg_vis, min_vis)
        cov_component = coverage_ratio * (SCORE_WEIGHTS["coverage"] * 100.0)
        frm_component = framing_score * (SCORE_WEIGHTS["framing"] * 100.0)
        cnf_component = pose_confidence * (SCORE_WEIGHTS["confidence"] * 100.0)

        raw_score = int(round(max(0.0, min(100.0, vis_component + cov_component + frm_component + cnf_component))))

        # Guard: cannot be raw-ready if critical joints are outside hard frame or coverage is incomplete
        has_critical_framing_issue = (
            len(out_of_frame_indices) > 0
            or framing_status in ("TOO_CLOSE", "TOO_FAR", "OUT_OF_FRAME")
        )
        raw_ready = (
            raw_score >= SCORE_READY_MIN
            and coverage_ratio >= 0.85
            and not has_critical_framing_issue
            and min_vis >= LOW_VISIBILITY_THRESHOLD
        )

        self._window.append(
            _FrameObservation(
                raw_score=raw_score,
                raw_ready=raw_ready,
                pose_detected=True,
                framing_status=framing_status,
                confidence=pose_confidence,
            )
        )

        # Build actionable warnings and recommendations
        warnings, recommendations = self._build_guidance(
            exercise=exercise,
            landmarks=landmarks,
            required_indices=required_indices,
            advisory_indices=advisory_indices,
            low_vis_indices=low_vis_indices,
            out_of_frame_indices=out_of_frame_indices,
            edge_clipped_indices=edge_clipped_indices,
            framing_status=framing_status,
            pose_confidence=pose_confidence,
        )

        # Rolling temporal stability decision
        window_count = len(self._window)
        avg_window_score = int(round(sum(o.raw_score for o in self._window) / window_count))
        ready_ratio = sum(1 for o in self._window if o.raw_ready) / window_count
        is_stable = window_count >= self.min_stability_frames

        if not is_stable:
            ready = False
            status = "CHECKING"
            state_label = "Checking camera position..."
            if "Hold still for a moment while the camera checks your position." not in recommendations:
                recommendations.append("Hold still for a moment while the camera checks your position.")
        elif avg_window_score >= SCORE_READY_MIN and ready_ratio >= READY_FRAME_RATIO_THRESHOLD and raw_score >= SCORE_ALMOST_READY_MIN:
            ready = True
            status = "READY"
            state_label = "Ready to start."
        elif avg_window_score >= SCORE_ALMOST_READY_MIN:
            ready = False
            status = "ALMOST READY"
            state_label = "Minor adjustment needed."
        else:
            ready = False
            status = "NOT READY"
            state_label = "Camera setup not ready."

        checks = self._build_checks_summary(
            body_visible=body_visible,
            visible_count=visible_count,
            total_required=total_required,
            camera_distance_status=camera_distance_status,
            framing_status=framing_status,
            pose_confidence=pose_confidence,
        )

        result = CameraReadinessResult(
            ready=ready,
            score=avg_window_score,
            raw_score=raw_score,
            status=status,
            state_label=state_label,
            body_visible=body_visible,
            required_landmarks_visible=visible_count,
            total_required_landmarks=total_required,
            min_required_visibility=round(min_vis, 2),
            avg_required_visibility=round(avg_vis, 2),
            pose_confidence=round(pose_confidence, 2),
            camera_distance_status=camera_distance_status,
            framing_status=framing_status,
            visibility_status=visibility_status,
            exercise=exercise,
            warnings=warnings,
            recommendations=recommendations,
            checks=checks,
            window_count=window_count,
            window_size=self.window_size,
            is_stable=is_stable,
        )
        self._last_valid_result = result
        return result

    def _handle_no_pose(
        self,
        exercise: str,
        spec: Dict[str, Any],
    ) -> CameraReadinessResult:
        self._consecutive_no_pose += 1
        total_required = len(spec.get("left_chain", spec.get("required", [])))

        self._window.append(
            _FrameObservation(
                raw_score=0,
                raw_ready=False,
                pose_detected=False,
                framing_status="NO_POSE",
                confidence=0.0,
            )
        )

        # Tolerate brief 1-2 frame landmark dropouts if already stably tracking
        if (
            self._consecutive_no_pose < NO_POSE_DROPOUT_TOLERANCE
            and self._last_valid_result is not None
            and self._last_valid_result.ready
        ):
            smoothed_score = int(round(sum(o.raw_score for o in self._window) / len(self._window)))
            if smoothed_score >= SCORE_READY_MIN:
                prev = self._last_valid_result
                return CameraReadinessResult(
                    ready=prev.ready,
                    score=smoothed_score,
                    raw_score=0,
                    status=prev.status,
                    state_label=prev.state_label,
                    body_visible=prev.body_visible,
                    required_landmarks_visible=prev.required_landmarks_visible,
                    total_required_landmarks=prev.total_required_landmarks,
                    min_required_visibility=prev.min_required_visibility,
                    avg_required_visibility=prev.avg_required_visibility,
                    pose_confidence=prev.pose_confidence,
                    camera_distance_status=prev.camera_distance_status,
                    framing_status=prev.framing_status,
                    visibility_status=prev.visibility_status,
                    exercise=exercise,
                    warnings=list(prev.warnings),
                    recommendations=list(prev.recommendations),
                    checks=dict(prev.checks),
                    window_count=len(self._window),
                    window_size=self.window_size,
                    is_stable=prev.is_stable,
                )

        any_pose_seen = any(o.pose_detected for o in self._window)
        status = "NOT READY" if any_pose_seen else "WAITING"
        state_label = "Move into frame..." if any_pose_seen else "Waiting for person..."
        avg_window_score = int(round(sum(o.raw_score for o in self._window) / len(self._window)))

        return CameraReadinessResult(
            ready=False,
            score=avg_window_score,
            raw_score=0,
            status=status,
            state_label=state_label,
            body_visible=False,
            required_landmarks_visible=0,
            total_required_landmarks=total_required,
            min_required_visibility=0.0,
            avg_required_visibility=0.0,
            pose_confidence=0.0,
            camera_distance_status="Unknown",
            framing_status="NO_POSE",
            visibility_status="NONE",
            exercise=exercise,
            warnings=["No pose detected in the camera view."],
            recommendations=["Step into the camera frame and face the camera."],
            checks=self._build_checks_summary(
                body_visible=False,
                visible_count=0,
                total_required=total_required,
                camera_distance_status="Unknown",
                framing_status="NO_POSE",
                pose_confidence=0.0,
            ),
            window_count=len(self._window),
            window_size=self.window_size,
            is_stable=len(self._window) >= self.min_stability_frames,
        )

    @staticmethod
    def _select_required_indices(
        landmarks: Sequence[Any],
        spec: Dict[str, Any],
    ) -> List[int]:
        if spec.get("mode") != "side_chain":
            return list(spec["required"])

        # For side-preferred exercises like Push-ups, evaluate the clearer body chain
        left_chain = spec["left_chain"]
        right_chain = spec["right_chain"]
        left_avg = sum(CameraReadinessService._clamp01(getattr(landmarks[i], "visibility", 0.0)) for i in left_chain) / len(left_chain)
        right_avg = sum(CameraReadinessService._clamp01(getattr(landmarks[i], "visibility", 0.0)) for i in right_chain) / len(right_chain)
        return list(left_chain if left_avg >= right_avg else right_chain)

    @staticmethod
    def _evaluate_framing(
        in_frame_coords: List[Tuple[float, float]],
        out_of_frame_indices: List[int],
        edge_clipped_indices: List[int],
        framing_profile: str,
        coverage_ratio: float,
    ) -> Tuple[str, str, float]:
        if not in_frame_coords:
            return "OUT_OF_FRAME", "Too close", 0.0

        bounds = FRAMING_BOUNDS.get(framing_profile, FRAMING_BOUNDS["full_body_vertical"])
        xs = [c[0] for c in in_frame_coords]
        ys = [c[1] for c in in_frame_coords]
        width_span = max(xs) - min(xs)
        height_span = max(ys) - min(ys)

        if framing_profile == "full_body_vertical":
            span = height_span
        else:
            span = max(width_span, height_span)

        # If landmarks fall outside [0.0, 1.0], the person is too close or off-center
        if out_of_frame_indices:
            if span >= bounds["ideal_min_span"] or len(out_of_frame_indices) >= 2:
                return "TOO_CLOSE", "Too close", 0.20
            return "OUT_OF_FRAME", "Partially out of frame", 0.25

        if span > bounds["max_span"] or (len(edge_clipped_indices) >= 2 and span > bounds["ideal_max_span"]):
            return "TOO_CLOSE", "Too close", 0.25

        if span < bounds["min_span"] and coverage_ratio >= 0.5:
            return "TOO_FAR", "Too far", 0.30

        if edge_clipped_indices:
            return "GOOD", "Good framing", 0.70

        if bounds["ideal_min_span"] <= span <= bounds["ideal_max_span"]:
            return "GOOD", "Good framing", 1.0

        if span < bounds["ideal_min_span"]:
            return "GOOD", "Slightly far", 0.75

        return "GOOD", "Slightly close", 0.75

    @staticmethod
    def _compute_visibility_component(avg_vis: float, min_vis: float) -> float:
        # Weight average visibility heavily while penalizing severely occluded joints
        effective_vis = 0.75 * avg_vis + 0.25 * min_vis
        return effective_vis * (SCORE_WEIGHTS["visibility"] * 100.0)

    def _build_guidance(
        self,
        exercise: str,
        landmarks: Sequence[Any],
        required_indices: List[int],
        advisory_indices: List[int],
        low_vis_indices: List[int],
        out_of_frame_indices: List[int],
        edge_clipped_indices: List[int],
        framing_status: str,
        pose_confidence: float,
    ) -> Tuple[List[str], List[str]]:
        warnings: List[str] = []
        recommendations: List[str] = []

        def add_warning(msg: str) -> None:
            if msg not in warnings:
                warnings.append(msg)

        def add_rec(msg: str) -> None:
            if msg not in recommendations:
                recommendations.append(msg)

        problem_set = set(low_vis_indices) | set(out_of_frame_indices) | set(edge_clipped_indices)

        # Framing distance guidance
        if framing_status == "TOO_CLOSE":
            add_warning("Subject appears too close to the camera.")
            add_rec("Move slightly farther from the camera.")
        elif framing_status == "TOO_FAR":
            add_warning("Subject appears too far from the camera.")
            add_rec("Move slightly closer to the camera.")
        elif framing_status == "OUT_OF_FRAME":
            add_warning("Required body landmarks are outside the frame.")
            add_rec("Center yourself in the camera frame.")

        # Anatomical group checks
        if {LEFT_SHOULDER, RIGHT_SHOULDER}.issubset(problem_set):
            add_warning("Both shoulders have low visibility or are near the frame edge.")
            add_rec("Keep both shoulders visible inside the frame.")
        elif LEFT_SHOULDER in problem_set and LEFT_SHOULDER in required_indices:
            add_warning("Left shoulder visibility is low.")
            add_rec("Adjust your angle so your left shoulder is clearly visible.")
        elif RIGHT_SHOULDER in problem_set and RIGHT_SHOULDER in required_indices:
            add_warning("Right shoulder visibility is low.")
            add_rec("Adjust your angle so your right shoulder is clearly visible.")

        # Arms (elbows / wrists)
        left_arm_issues = [i for i in (LEFT_ELBOW, LEFT_WRIST) if i in problem_set and i in required_indices]
        right_arm_issues = [i for i in (RIGHT_ELBOW, RIGHT_WRIST) if i in problem_set and i in required_indices]
        if left_arm_issues:
            if LEFT_WRIST in out_of_frame_indices or LEFT_WRIST in edge_clipped_indices:
                add_warning("Left wrist is outside or near the edge of the frame.")
            else:
                add_warning("Left arm visibility is low.")
            add_rec("Move your left arm into the frame.")
        if right_arm_issues:
            if RIGHT_WRIST in out_of_frame_indices or RIGHT_WRIST in edge_clipped_indices:
                add_warning("Right wrist is outside or near the edge of the frame.")
            else:
                add_warning("Right arm visibility is low.")
            add_rec("Move your right arm into the frame.")

        # Lower body (hips / knees / ankles)
        req_set = set(required_indices)
        lower_required = req_set & {LEFT_HIP, RIGHT_HIP, LEFT_KNEE, RIGHT_KNEE, LEFT_ANKLE, RIGHT_ANKLE}
        lower_issues = lower_required & problem_set

        if lower_required and len(lower_issues) >= max(4, len(lower_required) - 1):
            add_warning("Lower body is partially hidden or outside the frame.")
            add_rec("Make sure your full lower body is visible.")
        else:
            ankle_req = req_set & {LEFT_ANKLE, RIGHT_ANKLE}
            ankle_issues = ankle_req & problem_set
            if ankle_issues:
                add_warning("Ankles are outside or near the bottom edge of the frame.")
                add_rec("Step back so your ankles are visible.")

            knee_req = req_set & {LEFT_KNEE, RIGHT_KNEE}
            knee_issues = knee_req & problem_set
            if knee_issues and not ankle_issues:
                add_warning("Knees are not clearly visible.")
                add_rec("Adjust camera angle so your knees are clearly visible.")

            hip_req = req_set & {LEFT_HIP, RIGHT_HIP}
            hip_issues = hip_req & problem_set
            if hip_issues:
                add_warning("Hips are not clearly visible.")
                add_rec("Adjust framing so your hips remain inside the camera view.")

        # Advisory landmarks (e.g. hips for Biceps Curls / Shoulder Press posture checks)
        if advisory_indices and not warnings:
            adv_visible = sum(
                1 for idx in advisory_indices
                if (FRAME_HARD_MIN <= self._safe_float(getattr(landmarks[idx], "x", None), -1.0) <= FRAME_HARD_MAX)
                and (FRAME_HARD_MIN <= self._safe_float(getattr(landmarks[idx], "y", None), -1.0) <= FRAME_HARD_MAX)
                and self._clamp01(getattr(landmarks[idx], "visibility", 0.0)) >= LOW_VISIBILITY_THRESHOLD
            )
            if adv_visible == 0:
                note = "torso swing tracking" if exercise == "Biceps Curls (Dumbbell)" else "back alignment tracking"
                add_rec(f"Optional: step slightly back so your hips are visible for {note}.")

        # Overall pose confidence / lighting check
        if pose_confidence < 0.65:
            add_warning("Overall pose confidence is low.")
            add_rec("Improve lighting so pose landmarks are easier to detect.")

        return warnings, recommendations

    @staticmethod
    def _build_checks_summary(
        body_visible: bool,
        visible_count: int,
        total_required: int,
        camera_distance_status: str,
        framing_status: str,
        pose_confidence: float,
    ) -> Dict[str, Dict[str, Any]]:
        joints_ok = total_required > 0 and visible_count == total_required
        framing_ok = framing_status == "GOOD" and camera_distance_status == "Good framing"
        conf_ok = pose_confidence >= 0.70

        return {
            "body_visibility": {
                "label": "Body visibility",
                "passed": body_visible,
                "detail": "Visible" if body_visible else "Not fully visible",
            },
            "required_joints": {
                "label": "Required joints visible",
                "passed": joints_ok,
                "detail": f"{visible_count}/{total_required}",
            },
            "framing": {
                "label": "Camera framing",
                "passed": framing_ok,
                "detail": camera_distance_status,
            },
            "pose_confidence": {
                "label": "Pose confidence",
                "passed": conf_ok,
                "detail": f"{int(round(pose_confidence * 100))}%",
            },
        }

    @staticmethod
    def _safe_float(value: Any, default: float = 0.0) -> float:
        try:
            if value is None:
                return default
            return float(value)
        except (TypeError, ValueError):
            return default

    @staticmethod
    def _clamp01(value: Any) -> float:
        try:
            if value is None:
                return 0.0
            v = float(value)
        except (TypeError, ValueError):
            return 0.0
        return max(0.0, min(1.0, v))
