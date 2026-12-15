import streamlit as st
import os
import time
import pandas as pd
from pathlib import Path
from typing import Optional
from dotenv import load_dotenv
from services.auth.login_wall import render_login_wall
from services.state.session_defaults import initial_session_defaults
from services.config.workout_config import EXERCISE_OPTIONS
from services.ui.style_loader import load_css, inject_local_font, inject_webrtc_styles
from services.persistence.exercise_repository import (
    init_db,
    add_exercise,
    get_users_exercises,
    create_workout_session,
    end_workout_session,
    get_active_session,
    get_user_workout_sessions,
)
from streamlit_webrtc import webrtc_streamer, WebRtcMode
from services.vision.exercise_video_processor import VideoProcessorClass
from services.tracking.metrics import sync_metrics_update, sync_readiness_update
from services.tracking.camera_readiness_service import CameraReadinessResult
from services.tracking.movement_service import get_movement_service
from services.tracking.movement_fingerprint import get_exercise_movement_fingerprint
from services.tracking.symmetry_service import get_symmetry_analysis
from services.tracking.fatigue_service import calculate_session_fatigue
from services.persistence.fatigue_repository import (
    save_fatigue_summary,
    get_session_fatigue_summary,
    get_user_fatigue_history,
)
from services.tracking.adaptive_workout_service import evaluate_workout_adaptation
from services.persistence.adaptive_repository import (
    save_adaptive_recommendation,
    get_latest_recommendation,
    get_recommendation_history,
)
from services.tracking.explainable_coach_service import (
    generate_explainable_coaching_insights,
    SEVERITY_BADGES,
    CATEGORY_ICONS,
)
from services.tracking.movement_replay_service import (
    get_available_session_reps,
    analyze_rep_replay,
)
from services.tracking.workout_analytics_service import (
    get_user_workout_overview,
    get_consistency_metrics,
    get_exercise_volume_trend,
    get_exercise_movement_quality_trend,
    get_fatigue_progression_trend,
    get_symmetry_progression_trend,
    get_adaptive_readiness_progression,
    get_user_personal_records,
    get_progress_summary,
)
from groq import Groq
from services.coaching.llm import LLMCoach
from services.coaching.tts import TextToSpeech
from services.coaching.voice_pipeline import VoicePipeline, autoplay_audio

  
def _begin_workout_session(plan_exercise: str, plan_sets: int, plan_reps: int) -> None:
    """Initializes a new workout session and transitions the processor into tracking mode."""
    user_id = st.session_state.get("user_id")
    session_id = create_workout_session(user_id=user_id)
    st.session_state.active_session_id = session_id
    st.session_state.workout_start_time = time.time()
    get_movement_service().reset(exercise=plan_exercise, session_id=session_id)

    st.session_state.exercise_type = plan_exercise
    st.session_state.target_sets = int(plan_sets)
    st.session_state.reps_per_set = int(plan_reps)
    st.session_state.reps = 0
    st.session_state.sets_completed = 0
    st.session_state.current_set_reps = 0
    st.session_state.workout_completed = False
    st.session_state.workout_started = True
    st.session_state.pending_detector_reset = True
    st.session_state.set_cycle_started_at = time.time()
    st.session_state.last_saved_sets_completed = 0

    if st.session_state.voice_pipeline:
        result = st.session_state.voice_pipeline.process_event(
            event="workout_started",
            exercise=plan_exercise,
            metrics={}
        )
        if result:
            st.session_state.audio_to_play, st.session_state.coach_feedback = result

    st.session_state.last_notified_sets_completed = 0
    st.session_state.last_notified_workout_complete = False
    st.rerun()


def _render_camera_readiness_panel(
    readiness: Optional[CameraReadinessResult],
    exercise: str,
    camera_playing: bool,
) -> None:
    """Renders the compact Camera & Movement Readiness UI card."""
    st.markdown("#### 📷 Camera & Movement Readiness")

    with st.container(border=True):
        if not camera_playing:
            st.info(
                f"Click **START** on the camera above to verify pose visibility and framing for **{exercise}** before starting your workout."
            )
            st.caption("Input-quality check: verifies joint visibility and camera framing in real time.")
            return

        if readiness is None:
            st.info("Checking camera position...")
            return

        status_badges = {
            "READY": "🟢 READY",
            "ALMOST READY": "🟡 ALMOST READY / MINOR ADJUSTMENT",
            "NOT READY": "🔴 NOT READY",
            "CHECKING": "🔵 CHECKING",
            "WAITING": "⚪ WAITING",
        }
        badge = status_badges.get(readiness.status, readiness.status)

        top_col1, top_col2 = st.columns([2, 1])
        with top_col1:
            st.markdown(f"**Status:** {badge}")
            st.caption(f"{readiness.state_label} ({readiness.exercise})")
        with top_col2:
            st.metric("Readiness Score", f"{readiness.score}/100")

        st.progress(max(0.0, min(1.0, readiness.score / 100.0)))

        check_cols = st.columns(4)
        ordered_checks = ["body_visibility", "required_joints", "framing", "pose_confidence"]
        for col, key in zip(check_cols, ordered_checks):
            chk = readiness.checks.get(key)
            if chk:
                icon = "✓" if chk["passed"] else "⚠"
                with col:
                    st.markdown(f"**{icon} {chk['label']}**")
                    st.caption(chk["detail"])

        if readiness.warnings:
            for warn in readiness.warnings:
                st.warning(f"⚠ {warn}")

        if readiness.recommendations:
            for rec in readiness.recommendations:
                st.caption(f"👉 {rec}")
        elif readiness.ready:
            st.caption("Camera setup is acceptable for exercise tracking.")


def _load_environment() -> None:
    """Loads environment variables from project .env files without overriding set env vars."""
    app_dir = Path(__file__).resolve().parent
    for env_path in (app_dir / ".env", app_dir.parent / ".env"):
        if env_path.is_file():
            load_dotenv(dotenv_path=env_path, override=False)
    load_dotenv(override=False)


@st.cache_resource
def _init_db_once() -> bool:
    """Runs SQLite schema/migration initialization once per server process."""
    init_db()
    return True


def _render_live_workout_hud(exercise: str) -> None:
    """Renders compact real-time workout telemetry inside the live camera fragment."""
    reps = st.session_state.get("reps", 0)
    curr_set_reps = st.session_state.get("current_set_reps", 0)
    reps_per_set = st.session_state.get("reps_per_set", 0)
    sets_done = st.session_state.get("sets_completed", 0)
    target_sets = st.session_state.get("target_sets", 0)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Reps", f"{reps}")
    c2.metric("Set Progress", f"{curr_set_reps} / {reps_per_set}")
    c3.metric("Sets", f"{sets_done} / {target_sets}")

    if exercise == "Squats":
        c4.metric("Knee / Depth", f"{st.session_state.get('knee_angle', 0)}°", st.session_state.get("depth_status", "N/A"))
    elif exercise == "Push-ups":
        c4.metric("Elbow / Body", f"{st.session_state.get('elbow_angle', 0)}°", st.session_state.get("body_alignment", "N/A"))
    elif exercise == "Biceps Curls (Dumbbell)":
        c4.metric("Elbow / Swing", f"{st.session_state.get('elbow_angle', 0)}°", st.session_state.get("swing_status", "N/A"))
    elif exercise == "Shoulder Press":
        c4.metric("Elbow / Ext", f"{st.session_state.get('elbow_angle', 0)}°", st.session_state.get("extension_status", "N/A"))
    elif exercise == "Lunges":
        c4.metric("Knee / Balance", f"{st.session_state.get('front_knee_angle', 0)}°", st.session_state.get("balance_status", "N/A"))


def main():
    st.set_page_config(
        page_icon="🏋️‍♀️",
        page_title="AI Real-time GYM Coach",
        initial_sidebar_state="expanded",
        layout="centered"
    )

    _load_environment()

    load_css(os.path.join(os.getcwd(), "static", "style.css"))
    inject_local_font(os.path.join(os.getcwd(), "static", "AdobeClean.otf"), "AdobeClean")

    _init_db_once()

    if not render_login_wall():
        return 

    initial_session_defaults()

    if "voice_pipeline" not in st.session_state:
        try:
            api_key = os.environ.get("GROQ_API_KEY", "").strip()

            if not api_key and hasattr(st, "secrets") and "GROQ_API_KEY" in st.secrets:
                api_key = str(st.secrets["GROQ_API_KEY"]).strip()

            if not api_key:
                st.session_state.voice_pipeline = None
            else:
                groq_client = Groq(api_key=api_key)
                llm_coach = LLMCoach(groq_client)
                tts = TextToSpeech()
                st.session_state.voice_pipeline = VoicePipeline(llm_coach, tts)
        except Exception:
            st.session_state.voice_pipeline = None

    workout_started = st.session_state.get("workout_started", False)
    
    with st.sidebar:
        st.title("🏋️‍♂️ Apna AI Coach")

        if st.session_state.username:
            st.caption(f"👤 Login as {st.session_state.username}")

        st.divider()

        st.subheader("Workout Plan")

        if not workout_started:
            plan_exercise = st.selectbox("Exercise", options=EXERCISE_OPTIONS, key="plan_exercise")

            plan_sets = st.number_input("Sets", min_value=0, max_value=50, key="plan_sets", step=1)

            plan_reps = st.number_input("Reps per Set", min_value=0, max_value=50, key="plan_reps", step=1)

            user_id_preview = st.session_state.get("user_id")
            if user_id_preview:
                preview_rec = evaluate_workout_adaptation(
                    user_id=user_id_preview,
                    exercise=plan_exercise,
                    current_sets=int(plan_sets),
                    current_reps=int(plan_reps)
                )
                if preview_rec.get("is_ready"):
                    st.caption(f"💡 AI Suggestion: **{preview_rec['recommended_sets']} sets × {preview_rec['recommended_reps']} reps** ({preview_rec['recommendation']})")

            st.markdown("")

            preview_readiness = st.session_state.get("camera_readiness")
            preview_active = st.session_state.get("camera_preview_active", False)
            gate_blocked = False

            if preview_active and preview_readiness is not None:
                if preview_readiness.status == "READY":
                    st.success(f"🟢 Camera Ready ({preview_readiness.score}/100)")
                elif preview_readiness.status in ("ALMOST READY", "CHECKING"):
                    hint = preview_readiness.recommendations[0] if preview_readiness.recommendations else preview_readiness.state_label
                    st.warning(f"🟡 {preview_readiness.status} ({preview_readiness.score}/100)\n\n{hint}")
                else:
                    hint = preview_readiness.recommendations[0] if preview_readiness.recommendations else preview_readiness.state_label
                    st.error(f"🔴 Camera Not Ready ({preview_readiness.score}/100)\n\n{hint}")
                    gate_blocked = True
            else:
                st.caption("📷 Start the camera preview to check pose readiness before your workout.")

            start_session_button = st.button(
                "Start Workout",
                width="stretch",
                key="start_session_button",
                disabled=gate_blocked,
                help="Adjust your camera setup until READY, or click Start Anyway below." if gate_blocked else None,
            )

            override_start_button = False
            if gate_blocked:
                override_start_button = st.button(
                    "Start Anyway",
                    width="stretch",
                    key="override_start_session_button",
                    help="Proceed without waiting for full camera readiness.",
                )

            if start_session_button or override_start_button:
                _begin_workout_session(plan_exercise, int(plan_sets), int(plan_reps))
        else:
            exercise = st.session_state.get("exercise_type")
            sets = st.session_state.get("target_sets")
            reps = st.session_state.get("reps_per_set")

            st.info(f"**{exercise}** -- {sets} Sets / {reps} Reps")
            active_id = st.session_state.get("active_session_id")
            if active_id:
                st.caption(f"Session: `{active_id[:8]}...` 🟢 ACTIVE")

            end_session_button = st.button("End Workout", key="end_session_button", width="stretch")

            if end_session_button:
                active_session_id = st.session_state.get("active_session_id")
                user_id = st.session_state.get("user_id")

                # If there are unsaved reps from an incomplete set, persist them to exercises
                current_reps = st.session_state.get("reps", 0)
                last_saved_sets = st.session_state.get("last_saved_sets_completed", 0)
                reps_per_set = st.session_state.get("reps_per_set", 0)
                already_saved_reps = last_saved_sets * reps_per_set
                unsaved_reps = max(0, current_reps - already_saved_reps)

                now_ts = time.time()
                if unsaved_reps > 0 and user_id and exercise:
                    cycle_started = st.session_state.get("set_cycle_started_at", now_ts)
                    time_taken = max(0.0, now_ts - cycle_started)
                    add_exercise(user_id, exercise, unsaved_reps, 0, int(time_taken), session_id=active_session_id)

                # Persist final session fatigue summary before concluding session
                if active_session_id and user_id and exercise:
                    fatigue_data = calculate_session_fatigue(user_id=user_id, exercise=exercise, session_id=active_session_id)
                    if fatigue_data.get("is_ready"):
                        ind = fatigue_data.get("indicators", {})
                        save_fatigue_summary(
                            session_id=active_session_id,
                            user_id=user_id,
                            exercise=exercise,
                            score=fatigue_data["score"],
                            classification=fatigue_data["classification"]["status"],
                            rom_change_pct=ind.get("rom", {}).get("change_pct", 0.0),
                            duration_change_pct=ind.get("duration", {}).get("change_pct", 0.0),
                            variability_change_pct=ind.get("variability", {}).get("change_pct", 0.0),
                            symmetry_change_deg=ind.get("symmetry", {}).get("change_deg", 0.0),
                            reps_analyzed=fatigue_data["reps_analyzed"],
                            coaching_message=fatigue_data.get("coaching_message", "")
                        )

                    # Persist adaptive workout recommendation for next workout
                    rec = evaluate_workout_adaptation(
                        user_id=user_id,
                        exercise=exercise,
                        current_sets=st.session_state.get("target_sets", 3),
                        current_reps=st.session_state.get("reps_per_set", 10),
                        session_id=active_session_id
                    )
                    save_adaptive_recommendation(
                        user_id=user_id,
                        exercise=exercise,
                        recommendation=rec["recommendation"],
                        readiness_score=rec["readiness_score"],
                        performance_trend=rec["performance_trend"],
                        current_sets=rec["current_sets"],
                        current_reps=rec["current_reps"],
                        recommended_sets=rec["recommended_sets"],
                        recommended_reps=rec["recommended_reps"],
                        reason=rec["primary_reason"],
                        session_id=active_session_id
                    )

                # End the active workout session
                if active_session_id:
                    end_workout_session(session_id=active_session_id)
                    st.session_state.active_session_id = None
                elif user_id:
                    active_sess = get_active_session(user_id)
                    if active_sess:
                        end_workout_session(session_id=active_sess["session_id"])

                get_movement_service().reset()
                st.session_state.workout_started = False
                st.session_state.pending_detector_reset = True
                st.session_state.reps = 0
                st.session_state.sets_completed = 0
                st.session_state.current_set_reps = 0
                st.session_state.workout_completed = False
                st.session_state.last_saved_sets_completed = 0
                st.session_state.last_notified_sets_completed = 0
                st.session_state.last_notified_workout_complete = False
                
                if st.session_state.voice_pipeline:
                    result = st.session_state.voice_pipeline.process_event(
                        event="workout_completed",
                        exercise=exercise,
                        metrics={}
                    )
                    if result:
                        st.session_state.audio_to_play, st.session_state.coach_feedback = result

                st.rerun()

        if workout_started:
            st.divider()

            exercise = st.session_state.get("exercise_type")
            total_reps = st.session_state.get("reps")
            current_set_reps = st.session_state.get("current_set_reps")
            reps_per_set = st.session_state.get("reps_per_set")
            sets_completed = st.session_state.get("sets_completed")
            target_sets = st.session_state.get("target_sets")

            st.subheader("Progress")

            st.metric("Total Reps", f"{total_reps}")
            st.metric("Current Set Reps", f"{current_set_reps} / {reps_per_set}")
            st.metric("Sets Completed", f"{sets_completed} / {target_sets}")

            st.divider()

            if exercise == "Squats":
                st.subheader("Squat Metrics")
                st.metric("Knee Angle", f"{st.session_state.knee_angle}°")
                st.metric("Back Angle", f"{st.session_state.back_angle}°")
                st.metric("Depth Status", st.session_state.depth_status)

            elif exercise == "Push-ups":
                st.subheader("Push-up Metrics")
                st.metric("Elbow Angle", f"{st.session_state.elbow_angle}°")
                st.metric("Body Alignment", st.session_state.body_alignment)
                st.metric("Hip Position", st.session_state.hip_status)

            elif exercise == "Biceps Curls (Dumbbell)":
                st.subheader("Curl Metrics")
                st.metric("Elbow Angle", f"{st.session_state.elbow_angle}°")
                st.metric("Shoulder Stability", st.session_state.shoulder_status)
                st.metric("Swing Detection", st.session_state.swing_status)

            elif exercise == "Shoulder Press":
                st.subheader("Shoulder Press Metrics")
                st.metric("Elbow Angle", f"{st.session_state.elbow_angle}°")
                st.metric("Arm Extension", st.session_state.extension_status)
                st.metric("Back Arch", st.session_state.back_arch_status)

            elif exercise == "Lunges":
                st.subheader("Lunge Metrics")
                st.metric("Front Knee Angle", f"{st.session_state.front_knee_angle}°")
                st.metric("Torso Angle", f"{st.session_state.torso_angle}°")
                st.metric("Balance Status", st.session_state.balance_status)

            # Sidebar Personal Movement Snapshot
            user_id = st.session_state.get("user_id")
            active_id = st.session_state.get("active_session_id")
            if user_id and exercise:
                fp = get_exercise_movement_fingerprint(user_id, exercise, active_session_id=active_id)
                st.divider()
                st.subheader("🧬 Personal Baseline")
                if not fp["has_any_baseline"]:
                    st.caption("Building baseline (need ≥ 5 reps across workouts)")
                else:
                    curr_stats = fp.get("current_session", {})
                    key_metric = "knee_angle" if exercise == "Squats" else ("front_knee_angle" if exercise == "Lunges" else "elbow_angle")
                    base = fp["baselines"].get(key_metric, {})
                    if base.get("has_baseline"):
                        st.caption(f"**Baseline {base['label']}:** {base['display_range']}")
                        if key_metric in curr_stats:
                            c = curr_stats[key_metric]
                            st.caption(f"**Current Session:** {c['average']}{base['unit']}")
                            st.caption(f"**Status:** {c['comparison']['status']}")

                sym_snap = get_symmetry_analysis(user_id, exercise, active_session_id=active_id)
                if sym_snap.get("supported"):
                    st.divider()
                    st.subheader("⚖️ L–R Symmetry")
                    s_stats = sym_snap.get("session_stats")
                    if s_stats and s_stats.get("has_data"):
                        st.caption(f"**Left:** {s_stats['latest_left']}° | **Right:** {s_stats['latest_right']}°")
                        st.caption(f"**Diff:** {s_stats['latest_diff']}° ({s_stats['latest_classification']['status']})")
                        if sym_snap["baseline"].get("has_baseline"):
                            st.caption(f"**Baseline Diff:** {sym_snap['baseline']['display_range']}")
                    else:
                        st.caption("Waiting for bilateral rep data...")

                # Sidebar Fatigue Snapshot
                fatigue_live = calculate_session_fatigue(user_id=user_id, exercise=exercise, session_id=active_id)
                st.divider()
                st.subheader("🧠 Movement Fatigue")
                if not fatigue_live.get("is_ready"):
                    st.caption(fatigue_live.get("message", "Collecting reps..."))
                else:
                    c_info = fatigue_live["classification"]
                    st.caption(f"**State:** {c_info['badge']} {c_info['status']}")
                    st.caption(f"**Deterioration Score:** {fatigue_live['score']} / 100")
                    ind = fatigue_live.get("indicators", {})
                    st.caption(f"**ROM:** {ind.get('rom', {}).get('display', '-')} | **Tempo:** {ind.get('duration', {}).get('display', '-')}")

    st.title("AI Real-time GYM Coach")
    st.markdown("#### Real-time pose detection with proactive AI voice coaching")
 
    pending_audio = st.session_state.get("audio_to_play")
    if pending_audio:
        if autoplay_audio(pending_audio):
            st.session_state.audio_to_play = None

    if st.session_state.get("coach_feedback"):
        st.markdown("")
        st.success(f"🤖 **Coach:** {st.session_state.coach_feedback}")

    context = webrtc_streamer(
        key="exercise-analysis",
        mode=WebRtcMode.SENDRECV,
        video_processor_factory=VideoProcessorClass,
        rtc_configuration={"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]},
        media_stream_constraints={
            "video": True,
            "audio": False
        },
        async_processing=True
    )

    inject_webrtc_styles()

    if context.state.playing:
        if not workout_started:
            curr_readiness = st.session_state.get("camera_readiness")
            st.session_state["_last_app_sync_readiness"] = (
                st.session_state.get("camera_preview_active", False),
                curr_readiness.status if curr_readiness is not None else None,
            )
        else:
            st.session_state["_last_app_sync_workout"] = (
                st.session_state.get("reps", 0),
                st.session_state.get("sets_completed", 0),
                st.session_state.get("workout_completed", False),
                st.session_state.get("coach_feedback"),
                bool(st.session_state.get("audio_to_play")),
            )

        @st.fragment(run_every=0.25)
        def _live_camera_sync_fragment() -> None:
            if not context.state.playing:
                if not workout_started:
                    sync_readiness_update(
                        context,
                        st.session_state.get("plan_exercise", "Squats"),
                        workout_active=False,
                    )
                st.rerun(scope="app")
                return

            if not workout_started:
                selected_plan_exercise = st.session_state.get("plan_exercise", "Squats")
                readiness = sync_readiness_update(context, selected_plan_exercise, workout_active=False)
                _render_camera_readiness_panel(readiness, selected_plan_exercise, True)

                curr_gate_sig = (
                    st.session_state.get("camera_preview_active", False),
                    readiness.status if readiness is not None else None,
                )
                if curr_gate_sig != st.session_state.get("_last_app_sync_readiness"):
                    st.session_state["_last_app_sync_readiness"] = curr_gate_sig
                    st.rerun(scope="app")
            else:
                sync_metrics_update(context)
                active_exercise = st.session_state.get("exercise_type", "Squats")
                _render_live_workout_hud(active_exercise)

                live_readiness = st.session_state.get("camera_readiness")
                if live_readiness is not None and not live_readiness.ready:
                    top_rec = live_readiness.recommendations[0] if live_readiness.recommendations else live_readiness.state_label
                    st.warning(f"📷 **Pose Tracking Readiness ({live_readiness.score}/100):** {top_rec}")

                curr_workout_sig = (
                    st.session_state.get("reps", 0),
                    st.session_state.get("sets_completed", 0),
                    st.session_state.get("workout_completed", False),
                    st.session_state.get("coach_feedback"),
                    bool(st.session_state.get("audio_to_play")),
                )
                if curr_workout_sig != st.session_state.get("_last_app_sync_workout"):
                    st.session_state["_last_app_sync_workout"] = curr_workout_sig
                    st.rerun(scope="app")

        _live_camera_sync_fragment()
    else:
        if not workout_started:
            was_preview_active = st.session_state.get("camera_preview_active", False)
            selected_plan_exercise = st.session_state.get("plan_exercise", "Squats")
            readiness = sync_readiness_update(context, selected_plan_exercise, workout_active=False)
            _render_camera_readiness_panel(readiness, selected_plan_exercise, False)

            if was_preview_active:
                st.rerun()
        else:
            st.info("Click **START** on the camera above to begin live pose tracking.")

    st.divider()

    st.markdown("#### Workout History")

    user_id = st.session_state.get("user_id", 0)

    if isinstance(user_id, int):
        history_rows = get_users_exercises(user_id)

        arr = [
            {
                "Exercise": row['exercise_name'],
                "Reps": row['reps'],
                "Sets": row['sets'],
                "Time (sec)": row['time'],
                "Date": row['created_at']
            }
            for row in history_rows
        ]

        df = pd.DataFrame(arr)

        if not df.empty:
            df["Date"] = pd.to_datetime(df["Date"]).dt.date
            agg_df = df.groupby(["Exercise", "Date"]).agg({
                "Reps": 'sum',
                "Sets": "sum",
                "Time (sec)": "sum"
            }).reset_index()
            agg_df.index += 1
            st.table(agg_df, border="horizontal")
        else:
            st.info("No workout history found.")

        st.markdown("#### Workout Sessions")
        sessions = get_user_workout_sessions(user_id)
        if sessions:
            sess_arr = [
                {
                    "Session ID": s['session_id'][:8] + "...",
                    "Start Time": s['start_time'],
                    "End Time": s['end_time'] or "-",
                    "Duration": f"{int(s['duration'])}s",
                    "Exercises": s['total_exercises'],
                    "Total Reps": s['total_repetitions'],
                    "Status": s['status']
                }
                for s in sessions
            ]
            st.table(pd.DataFrame(sess_arr), border="horizontal")
        else:
            st.info("No workout sessions recorded yet.")

        st.divider()
        st.markdown("#### 🧬 Personal Movement Fingerprint")

        active_ex = st.session_state.get("exercise_type", "Squats")
        default_idx = EXERCISE_OPTIONS.index(active_ex) if active_ex in EXERCISE_OPTIONS else 0
        selected_fp_exercise = st.selectbox(
            "Exercise Profile",
            options=EXERCISE_OPTIONS,
            index=default_idx,
            key="fp_exercise_select"
        )

        fp = get_exercise_movement_fingerprint(
            user_id=user_id,
            exercise=selected_fp_exercise,
            active_session_id=st.session_state.get("active_session_id")
        )

        if not fp["has_any_baseline"]:
            st.info("ℹ️ Not enough workout history to build your personal movement baseline yet. Complete at least 5 repetitions across workouts to establish your personal baseline.")
        else:
            metric_cols = st.columns(len(fp["baselines"]))
            for idx, (m_key, b) in enumerate(fp["baselines"].items()):
                with metric_cols[idx]:
                    st.markdown(f"**{b['label']}**")
                    if b.get("has_baseline"):
                        st.metric("Personal Baseline", b["display_range"], help=f"Computed from {b['count']} historical reps")
                        curr_info = fp.get("current_session", {}).get(m_key)
                        if curr_info:
                            st.metric("Current Session", f"{curr_info['average']}{b['unit']}")
                            st.caption(f"Status: **{curr_info['comparison']['status']}**")
                            st.caption(f"_{curr_info['comparison']['interpretation']}_")
                        else:
                            st.caption("_No reps recorded in active session yet_")
                    else:
                        st.caption(b.get("message", "Building baseline..."))

        st.divider()
        st.markdown("#### ⚖️ Left–Right Movement Symmetry")

        selected_sym_exercise = st.selectbox(
            "Exercise Symmetry Profile",
            options=EXERCISE_OPTIONS,
            index=default_idx,
            key="sym_exercise_select"
        )

        sym = get_symmetry_analysis(
            user_id=user_id,
            exercise=selected_sym_exercise,
            active_session_id=st.session_state.get("active_session_id")
        )

        if not sym.get("supported"):
            st.info(f"ℹ️ {sym.get('reason', 'Left-right symmetry analysis is not supported for this exercise.')}")
        else:
            s_stats = sym.get("session_stats")
            base = sym.get("baseline", {})
            base_comp = sym.get("baseline_comparison")

            col1, col2, col3, col4 = st.columns(4)

            with col1:
                st.markdown(f"**Left {sym['metric_label']}**")
                if s_stats and s_stats.get("has_data"):
                    st.metric("Session Avg", f"{s_stats['avg_left']}{sym['unit']}")
                    st.caption(f"Latest: {s_stats['latest_left']}{sym['unit']}")
                else:
                    st.caption("_No session data yet_")

            with col2:
                st.markdown(f"**Right {sym['metric_label']}**")
                if s_stats and s_stats.get("has_data"):
                    st.metric("Session Avg", f"{s_stats['avg_right']}{sym['unit']}")
                    st.caption(f"Latest: {s_stats['latest_right']}{sym['unit']}")
                else:
                    st.caption("_No session data yet_")

            with col3:
                st.markdown("**Average Difference**")
                if s_stats and s_stats.get("has_data"):
                    st.metric("Avg Diff", f"{s_stats['avg_diff']}{sym['unit']}")
                    st.caption(f"Max Diff: {s_stats['max_diff']}{sym['unit']}")
                    st.caption(f"Status: **{s_stats['classification']['badge']} {s_stats['classification']['status']}**")
                else:
                    st.caption("_No session data yet_")

            with col4:
                st.markdown("**Personal Baseline**")
                if base.get("has_baseline"):
                    st.metric("Baseline Diff", base["display_range"], help=f"Computed from {base['count']} historical reps")
                    if base_comp:
                        st.caption(f"Current vs Baseline: **{base_comp['status']}**")
                        st.caption(f"_{base_comp['interpretation']}_")
                else:
                    st.caption(base.get("message", "Building baseline..."))

        st.divider()
        st.markdown("#### 🧠 Movement Fatigue Analysis")

        selected_fatigue_exercise = st.selectbox(
            "Exercise Fatigue Profile",
            options=EXERCISE_OPTIONS,
            index=default_idx,
            key="fatigue_exercise_select"
        )

        active_sess_id = st.session_state.get("active_session_id")
        fatigue_res = None

        # If there is an active workout matching the selected exercise, show live session analysis
        if active_sess_id and st.session_state.get("exercise_type") == selected_fatigue_exercise:
            fatigue_res = calculate_session_fatigue(user_id=user_id, exercise=selected_fatigue_exercise, session_id=active_sess_id)

        # Check for saved summary of the most recent completed workout
        saved_summary = None
        if not fatigue_res or not fatigue_res.get("is_ready"):
            history_fatigue = get_user_fatigue_history(user_id=user_id, exercise=selected_fatigue_exercise)
            if history_fatigue:
                saved_summary = history_fatigue[0]

        if fatigue_res and fatigue_res.get("is_ready"):
            # Live workout session fatigue
            cls_info = fatigue_res["classification"]
            score = fatigue_res["score"]
            ind = fatigue_res.get("indicators", {})

            st.markdown(f"**Movement State:** {cls_info['badge']} **{cls_info['status']}** &nbsp;|&nbsp; **Deterioration Score:** `{score} / 100`")
            st.caption(cls_info["summary"])
            st.progress(score / 100.0)

            col1, col2, col3, col4, col5 = st.columns(5)
            with col1:
                st.markdown("**Range of Motion**")
                rom_info = ind.get("rom", {})
                st.metric(rom_info.get("label", "ROM"), rom_info.get("display", "-"))
                if rom_info.get("available"):
                    st.caption(f"Early: {rom_info['early_avg']}{rom_info['unit']} → Recent: {rom_info['recent_avg']}{rom_info['unit']}")

            with col2:
                st.markdown("**Rep Duration**")
                dur_info = ind.get("duration", {})
                st.metric("Tempo", dur_info.get("display", "-"))
                if dur_info.get("available"):
                    st.caption(f"Early: {dur_info['early_avg']}s → Recent: {dur_info['recent_avg']}s")

            with col3:
                st.markdown("**Variability**")
                var_info = ind.get("variability", {})
                st.metric("Consistency", var_info.get("display", "-"))
                if var_info.get("available"):
                    st.caption(f"Std Dev: {var_info['early_std']}° → {var_info['recent_std']}°")

            with col4:
                st.markdown("**Symmetry**")
                sym_info = ind.get("symmetry", {})
                st.metric("L-R Diff", sym_info.get("display", "-"))
                if sym_info.get("available") and sym_info.get("early_diff") is not None:
                    st.caption(f"Early: {sym_info['early_diff']}° → Recent: {sym_info['recent_diff']}°")

            with col5:
                st.markdown("**Personal Baseline**")
                base_info = ind.get("baseline", {})
                st.metric("Baseline Deviation", base_info.get("display", "-"))
                if base_info.get("available"):
                    st.caption(f"Status: {base_info.get('status_text', '')}")

            st.info(f"💡 **Movement Guidance:** {fatigue_res.get('coaching_message', '')}")

        elif saved_summary:
            from services.tracking.fatigue_service import classify_movement_deterioration
            cls_info = classify_movement_deterioration(saved_summary["score"])

            st.markdown(f"**Last Session Movement State:** {cls_info['badge']} **{saved_summary['classification']}** &nbsp;|&nbsp; **Score:** `{saved_summary['score']} / 100`")
            st.caption(f"Recorded on {saved_summary['created_at']} across {saved_summary['reps_analyzed']} completed repetitions.")
            st.progress(saved_summary["score"] / 100.0)

            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.markdown("**Range of Motion**")
                rom_chg = saved_summary["rom_change_pct"]
                st.metric("ROM Change", f"↓ {rom_chg:.1f}%" if rom_chg > 1.0 else "Consistent")

            with col2:
                st.markdown("**Rep Duration**")
                dur_chg = saved_summary["duration_change_pct"]
                st.metric("Duration Change", f"↑ {dur_chg:.1f}%" if dur_chg > 1.0 else "Consistent")

            with col3:
                st.markdown("**Variability**")
                var_chg = saved_summary["variability_change_pct"]
                st.metric("Variability Change", f"↑ {var_chg:.1f}%" if var_chg > 1.0 else "Consistent")

            with col4:
                st.markdown("**Symmetry**")
                sym_chg = saved_summary["symmetry_change_deg"]
                st.metric("Symmetry Change", f"↑ {sym_chg:.1f}°" if sym_chg > 0.5 else "Consistent")

            if saved_summary["coaching_message"]:
                st.info(f"💡 **Session Movement Note:** {saved_summary['coaching_message']}")
        else:
            if active_sess_id and st.session_state.get("exercise_type") == selected_fatigue_exercise and fatigue_res:
                st.info(f"ℹ️ {fatigue_res.get('message', 'Collecting more repetitions for fatigue analysis.')}")
            else:
                st.info("ℹ️ No fatigue analysis records found for this exercise. Complete a workout session with at least 6 repetitions to generate fatigue analytics.")

        # Show historical session fatigue summary table if available
        all_fatigue_history = get_user_fatigue_history(user_id=user_id, exercise=selected_fatigue_exercise)
        if all_fatigue_history:
            st.markdown("##### Session Fatigue History")
            fatigue_table_data = [
                {
                    "Date": str(row["created_at"])[:19],
                    "Exercise": row["exercise"],
                    "Reps": row["reps_analyzed"],
                    "Score": f"{row['score']} / 100",
                    "Classification": row["classification"],
                    "ROM Loss": f"{row['rom_change_pct']}%",
                    "Tempo Slowdown": f"{row['duration_change_pct']}%",
                }
                for row in all_fatigue_history
            ]
            st.table(pd.DataFrame(fatigue_table_data), border="horizontal")

        st.divider()
        st.markdown("#### 🏋️ Adaptive Workout Intelligence")

        selected_adaptive_exercise = st.selectbox(
            "Exercise Adaptation Profile",
            options=EXERCISE_OPTIONS,
            index=default_idx,
            key="adaptive_exercise_select"
        )

        current_plan_sets = st.session_state.get("plan_sets", 3)
        current_plan_reps = st.session_state.get("plan_reps", 10)

        adaptation_result = evaluate_workout_adaptation(
            user_id=user_id,
            exercise=selected_adaptive_exercise,
            current_sets=current_plan_sets,
            current_reps=current_plan_reps,
            session_id=st.session_state.get("active_session_id")
        )

        # Recommendation and Movement Readiness Card
        col_rec1, col_rec2 = st.columns([2, 1])
        with col_rec1:
            st.markdown(f"**Recommendation:** {adaptation_result['recommendation_badge']}")
            st.caption(f"**Movement Readiness Score:** `{adaptation_result['readiness_score']} / 100` &nbsp;|&nbsp; **Recent Trend:** `{adaptation_result['performance_trend']}`")
            st.progress(adaptation_result['readiness_score'] / 100.0)
        with col_rec2:
            st.metric("Movement Readiness", f"{adaptation_result['readiness_score']} / 100", delta=adaptation_result['performance_trend'])

        # Side-by-side comparison of Current vs Recommended workout plans
        card_col1, card_col2 = st.columns(2)
        with card_col1:
            st.info(f"**Current Workout Plan**\n\n📌 **{current_plan_sets} Sets × {current_plan_reps} Reps**\n\n_(Configured in sidebar)_")
        with card_col2:
            rec_sets = adaptation_result['recommended_sets']
            rec_reps = adaptation_result['recommended_reps']
            st.success(f"**Recommended Workout Plan**\n\n🎯 **{rec_sets} Sets × {rec_reps} Reps**\n\n_({adaptation_result['recommendation']})_")

        # Interactive Apply Recommendation Button
        if (rec_sets != current_plan_sets or rec_reps != current_plan_reps) and not workout_started:
            if st.button("Apply Recommendation", key="apply_adaptive_rec_btn", help="Update your sidebar workout plan with the recommended sets and reps."):
                st.session_state["plan_sets"] = int(rec_sets)
                st.session_state["plan_reps"] = int(rec_reps)
                st.toast(f"Updated workout plan to {rec_sets} sets × {rec_reps} reps!")
                st.rerun()

        # Transparent bulleted explanation
        st.markdown("**Why this recommendation?**")
        for r_text in adaptation_result["reasons"]:
            st.markdown(f"- {r_text}")

        # Historical Adaptation Records
        rec_history = get_recommendation_history(user_id=user_id, exercise=selected_adaptive_exercise)
        if rec_history:
            st.markdown("##### Adaptation History")
            history_table_data = [
                {
                    "Date": str(row["created_at"])[:19],
                    "Exercise": row["exercise"],
                    "Readiness": f"{row['readiness_score']} / 100",
                    "Trend": row["performance_trend"],
                    "Current": f"{row['current_sets']} × {row['current_reps']}",
                    "Recommended": f"{row['recommended_sets']} × {row['recommended_reps']}",
                    "Recommendation": row["recommendation"],
                }
                for row in rec_history
            ]
            st.table(pd.DataFrame(history_table_data), border="horizontal")

        st.divider()
        st.markdown("#### 🧠 Explainable AI Coach")

        selected_coach_exercise = st.selectbox(
            "Exercise Coaching Profile",
            options=EXERCISE_OPTIONS,
            index=default_idx,
            key="coach_exercise_select"
        )

        live_m = {}
        if workout_started and st.session_state.get("exercise_type") == selected_coach_exercise:
            live_m = {
                "knee_angle": st.session_state.get("knee_angle"),
                "back_angle": st.session_state.get("back_angle"),
                "depth_status": st.session_state.get("depth_status"),
                "elbow_angle": st.session_state.get("elbow_angle"),
                "body_alignment": st.session_state.get("body_alignment"),
                "hip_status": st.session_state.get("hip_status"),
                "shoulder_status": st.session_state.get("shoulder_status"),
                "swing_status": st.session_state.get("swing_status"),
                "extension_status": st.session_state.get("extension_status"),
                "back_arch_status": st.session_state.get("back_arch_status"),
                "front_knee_angle": st.session_state.get("front_knee_angle"),
                "torso_angle": st.session_state.get("torso_angle"),
                "balance_status": st.session_state.get("balance_status"),
            }

        coaching_insights = generate_explainable_coaching_insights(
            user_id=user_id,
            exercise=selected_coach_exercise,
            session_id=st.session_state.get("active_session_id"),
            live_metrics=live_m,
            current_sets=st.session_state.get("plan_sets", 3),
            current_reps=st.session_state.get("plan_reps", 10),
            max_insights=4
        )

        if coaching_insights:
            for ins in coaching_insights:
                sev_badge = SEVERITY_BADGES.get(ins["severity"], ins["severity"])
                cat_icon = CATEGORY_ICONS.get(ins["category"], ins["category"])

                with st.container(border=True):
                    head_col1, head_col2 = st.columns([3, 1])
                    with head_col1:
                        st.markdown(f"**{cat_icon}** &nbsp;•&nbsp; `{sev_badge}`")
                    with head_col2:
                        st.caption(f"Confidence: **{ins['confidence']}**")

                    st.markdown(f"**What Happened:** {ins['what_happened']}")

                    info_col1, info_col2 = st.columns(2)
                    with info_col1:
                        st.markdown(f"**🔍 Evidence ({ins['metric']}):**")
                        st.markdown(f"- Observed: `{ins['observed_value']}`")
                        st.markdown(f"- Reference: `{ins['reference_value']}`")
                        if ins['deviation'] and ins['deviation'] != 'N/A':
                            st.markdown(f"- Deviation: `{ins['deviation']}`")
                    with info_col2:
                        st.markdown(f"**🧬 Baseline Comparison:**")
                        st.caption(ins['baseline_comparison'])
                        st.markdown(f"**💡 Why:**")
                        st.caption(ins['why'])

                    st.info(f"👉 **What To Do:** {ins['actionable_correction']}")
        else:
            st.info("ℹ️ Complete a workout session or perform repetitions to generate explainable AI coaching insights.")

        st.divider()
        st.markdown("#### 🎥 Movement Replay & What Went Wrong?")

        selected_replay_exercise = st.selectbox(
            "Exercise Replay Profile",
            options=EXERCISE_OPTIONS,
            index=default_idx,
            key="replay_exercise_select"
        )

        all_user_sessions = get_user_workout_sessions(user_id)
        active_sess_id = st.session_state.get("active_session_id")

        session_choices = {}
        if active_sess_id:
            session_choices[f"🟢 Active Session ({active_sess_id[:8]}...)"] = active_sess_id

        if all_user_sessions:
            for s in all_user_sessions:
                s_id = s["session_id"]
                label = f"Session {s_id[:8]}... | {s['start_time']} ({s['status']})"
                if s_id not in session_choices.values():
                    session_choices[label] = s_id

        if not session_choices:
            st.info("ℹ️ No workout sessions recorded yet. Start and complete a workout session to unlock repetition movement replay.")
        else:
            selected_session_label = st.selectbox(
                "Select Workout Session",
                options=list(session_choices.keys()),
                key="replay_session_select"
            )
            inspect_session_id = session_choices[selected_session_label]

            available_reps = get_available_session_reps(inspect_session_id, selected_replay_exercise)

            if not available_reps:
                st.info(f"ℹ️ No completed repetitions found for {selected_replay_exercise} in this session.")
            else:
                rep_cols = st.columns([2, 2])
                with rep_cols[0]:
                    selected_rep = st.selectbox(
                        "Select Repetition to Inspect",
                        options=available_reps,
                        index=len(available_reps) - 1,
                        format_func=lambda r: f"Repetition {r}",
                        key="replay_rep_select"
                    )

                replay_result = analyze_rep_replay(
                    user_id=user_id,
                    session_id=inspect_session_id,
                    exercise=selected_replay_exercise,
                    rep_index=selected_rep
                )

                if not replay_result.get("has_replay_data"):
                    st.info(f"ℹ️ {replay_result.get('message', 'Replay data is not available for this repetition.')}")
                else:
                    sev = replay_result["severity"]
                    sev_color = "🟢" if sev == "OPTIMAL" else ("🟡" if sev == "MODERATE" else "🟠")

                    with st.container(border=True):
                        st.markdown(f"##### {sev_color} Rep {selected_rep} — {replay_result['issue_category']}")
                        st.caption(f"Confidence: **{replay_result['confidence']}** | Reference Source: **{replay_result['reference_source']}**")

                        stat_col1, stat_col2, stat_col3 = st.columns(3)
                        with stat_col1:
                            st.metric("Observed Peak", f"{replay_result['observed_peak']}{replay_result['unit']}")
                        with stat_col2:
                            st.metric("Reference Peak", f"{replay_result['reference_peak']}{replay_result['unit']}")
                        with stat_col3:
                            st.metric("Maximum Deviation", f"{replay_result['maximum_deviation']}{replay_result['unit']}", help=f"Deviation occurred at {replay_result['deviation_phase']}")

                        st.markdown(f"**Deviation Phase:** `{replay_result['deviation_phase']}`")
                        st.markdown(f"**What Happened:** {replay_result['what_went_wrong']}")
                        st.markdown(f"**Why It Matters:** {replay_result['why_it_matters']}")

                        if replay_result.get("fatigue_context"):
                            st.caption(f"⏳ **Fatigue Context:** {replay_result['fatigue_context']}")
                        if replay_result.get("symmetry_context"):
                            st.caption(f"⚖️ **Symmetry Context:** {replay_result['symmetry_context']}")

                        st.info(f"👉 **Correction:** {replay_result['correction']}")

                        # Actual vs Reference Trajectory Chart
                        st.markdown("###### Movement Trajectory Curve (Actual vs Reference)")
                        chart_data = {
                            "Movement Phase": [p["phase_label"] for p in replay_result["phase_comparisons"]],
                            "Actual Rep": [p["actual_angle"] for p in replay_result["phase_comparisons"]],
                            "Reference": [p["reference_angle"] for p in replay_result["phase_comparisons"]],
                        }
                        chart_df = pd.DataFrame(chart_data).set_index("Movement Phase")
                        st.line_chart(chart_df)

        st.divider()
        st.markdown("#### 📊 Workout Analytics & Progress")

        user_overview = get_user_workout_overview(user_id)
        consistency_data = get_consistency_metrics(user_id)

        # 1. High-Level Overview Metrics Cards
        ov_col1, ov_col2, ov_col3, ov_col4 = st.columns(4)
        with ov_col1:
            streak_text = f"🔥 {user_overview['current_streak_days']} Day Streak" if user_overview['current_streak_days'] > 0 else "Streak Inactive"
            st.metric("Workouts Completed", user_overview["total_completed_workouts"], delta=streak_text)
            st.caption(f"Latest: {user_overview['latest_workout_date']}")

        with ov_col2:
            st.metric("Total Volume", f"{user_overview['total_repetitions']} Reps")
            st.caption(f"{user_overview['total_sets']} Total Sets Logged")

        with ov_col3:
            st.metric("Total Workout Time", user_overview["total_workout_time_display"])
            if consistency_data.get("has_data"):
                st.caption(f"Avg Session: {consistency_data['avg_duration_min']} mins")

        with ov_col4:
            st.metric("Top Exercise", user_overview["most_frequent_exercise"])
            st.caption(f"Consistency: **{consistency_data.get('consistency_rating', 'Developing')}**")

        st.markdown("")

        # 2. Exercise Selection for Targeted Analytics
        selected_analytics_exercise = st.selectbox(
            "Exercise Analytics Profile",
            options=EXERCISE_OPTIONS,
            index=default_idx,
            key="analytics_exercise_select"
        )

        # 3. Deterministic Progress Summary Banner
        prog_summary = get_progress_summary(user_id, selected_analytics_exercise)
        with st.container(border=True):
            st.markdown(f"##### 🎯 Progress Summary — {selected_analytics_exercise}")
            st.caption(prog_summary["message"])

            # Status Badges Grid
            badge_cols = st.columns(5)
            badge_items = list(prog_summary["badges"].items())
            for b_idx, (b_title, b_status) in enumerate(badge_items):
                with badge_cols[b_idx]:
                    st.markdown(f"**{b_title}**")
                    st.caption(f"`{b_status}`")

            st.info(f"💡 **Key Takeaway:** {prog_summary['takeaway']}")

        # 4. Multi-Dimensional Analytics Tabs
        tab_vol, tab_qual, tab_fatigue, tab_sym, tab_prs = st.tabs([
            "📈 Volume Progress",
            "🧬 Movement Quality",
            "⏳ Fatigue Trend",
            "⚖️ Symmetry Progress",
            "🏆 Personal Records & Readiness"
        ])

        with tab_vol:
            st.markdown(f"##### Historical Volume Progression — {selected_analytics_exercise}")
            vol_trend = get_exercise_volume_trend(user_id, selected_analytics_exercise)
            if not vol_trend.get("has_data") or len(vol_trend.get("points", [])) == 0:
                st.info(vol_trend.get("summary", "No volume data recorded yet."))
            else:
                vol_metric_col1, vol_metric_col2 = st.columns(2)
                with vol_metric_col1:
                    st.metric("Volume Trend", vol_trend["trend"], delta=f"{vol_trend['pct_change']}% change" if vol_trend['session_count'] >= 2 else None)
                with vol_metric_col2:
                    st.caption(vol_trend["summary"])

                vol_df_data = {
                    "Session": [p["session_label"] for p in vol_trend["points"]],
                    "Total Repetitions": [p["reps"] for p in vol_trend["points"]],
                }
                vol_chart_df = pd.DataFrame(vol_df_data).set_index("Session")
                st.bar_chart(vol_chart_df)
                st.caption("_Note: Increased repetition volume reflects capacity, but true progress requires maintaining consistent movement quality._")

        with tab_qual:
            st.markdown(f"##### Movement Quality & Baseline Alignment — {selected_analytics_exercise}")
            qual_trend = get_exercise_movement_quality_trend(user_id, selected_analytics_exercise)
            if not qual_trend.get("has_data") or len(qual_trend.get("points", [])) == 0:
                st.info(qual_trend.get("summary", "No movement quality measurements available yet."))
            else:
                q_col1, q_col2 = st.columns(2)
                with q_col1:
                    st.metric("Quality Trend", qual_trend["trend"])
                with q_col2:
                    st.caption(qual_trend["summary"])
                    if qual_trend.get("has_baseline"):
                        st.caption(f"Personal Baseline Mean: **{qual_trend['baseline_mean']}{qual_trend['unit']}** (Typical Range: {qual_trend['baseline_range']})")
                    else:
                        st.caption("_Building personal baseline (need ≥ 5 reps across workouts)_")

                # Multi-line chart comparing Session Avg vs Baseline Mean and Range
                qual_chart_data = {
                    "Session": [p["session_label"] for p in qual_trend["points"]],
                    "Session Average": [p["avg_angle"] for p in qual_trend["points"]],
                }
                if qual_trend.get("has_baseline"):
                    qual_chart_data["Baseline Mean"] = [p["baseline_mean"] for p in qual_trend["points"]]
                    qual_chart_data["Baseline Lower Bound"] = [p["baseline_lower"] for p in qual_trend["points"]]
                    qual_chart_data["Baseline Upper Bound"] = [p["baseline_upper"] for p in qual_trend["points"]]

                qual_df = pd.DataFrame(qual_chart_data).set_index("Session")
                st.line_chart(qual_df)
                st.caption(f"_Tracking {qual_trend['metric_label']}. Stable alignment within your baseline envelope indicates sound movement mechanics._")

        with tab_fatigue:
            st.markdown(f"##### Within-Session Fatigue Deterioration Trend — {selected_analytics_exercise}")
            fatigue_trend = get_fatigue_progression_trend(user_id, selected_analytics_exercise)
            if not fatigue_trend.get("has_data") or len(fatigue_trend.get("points", [])) == 0:
                st.info(fatigue_trend.get("summary", "No fatigue session summaries stored yet."))
            else:
                f_col1, f_col2 = st.columns(2)
                with f_col1:
                    st.metric("Fatigue Trend", fatigue_trend["trend"])
                with f_col2:
                    st.caption(fatigue_trend["summary"])
                    st.caption("_Deterioration score represents loss of depth, tempo slowdown, and variability. Lower scores indicate superior stamina._")

                fatigue_df_data = {
                    "Session": [p["session_label"] for p in fatigue_trend["points"]],
                    "Deterioration Score (0–100)": [p["score"] for p in fatigue_trend["points"]],
                }
                f_df = pd.DataFrame(fatigue_df_data).set_index("Session")
                st.line_chart(f_df)

        with tab_sym:
            st.markdown(f"##### Bilateral Symmetry Progress — {selected_analytics_exercise}")
            sym_trend = get_symmetry_progression_trend(user_id, selected_analytics_exercise)
            if not sym_trend.get("supported"):
                st.info(f"ℹ️ {sym_trend.get('reason', 'Bilateral symmetry is not applicable for this exercise.')}")
            elif not sym_trend.get("has_data") or len(sym_trend.get("points", [])) == 0:
                st.info(sym_trend.get("summary", "No bilateral symmetry observations recorded yet."))
            else:
                s_col1, s_col2 = st.columns(2)
                with s_col1:
                    st.metric("Symmetry Trend", sym_trend["trend"])
                with s_col2:
                    st.caption(sym_trend["summary"])
                    st.caption("_Measured as absolute difference |Left - Right|. Values ≤ 6° reflect sound bilateral balance._")

                sym_df_data = {
                    "Session": [p["session_label"] for p in sym_trend["points"]],
                    "Average Difference (°)": [p["avg_diff"] for p in sym_trend["points"]],
                }
                s_df = pd.DataFrame(sym_df_data).set_index("Session")
                st.line_chart(s_df)

        with tab_prs:
            st.markdown(f"##### 🏆 Personal Fitness Records & Adaptive Readiness — {selected_analytics_exercise}")
            pr_list = get_user_personal_records(user_id, selected_analytics_exercise)
            if not pr_list:
                st.info("ℹ️ Complete workout sessions to establish your personal fitness records.")
            else:
                pr_cols = st.columns(len(pr_list))
                for pr_idx, pr in enumerate(pr_list):
                    with pr_cols[pr_idx]:
                        st.markdown(f"**{pr['icon']} {pr['title']}**")
                        st.metric(pr["category"], pr["value"])
                        st.caption(pr["context"])

            st.divider()
            st.markdown("###### Adaptive Readiness Progression")
            readiness_trend = get_adaptive_readiness_progression(user_id, selected_analytics_exercise)
            if not readiness_trend.get("has_data") or len(readiness_trend.get("points", [])) == 0:
                st.info(readiness_trend.get("summary", "No adaptive readiness history stored yet."))
            else:
                r_col1, r_col2 = st.columns(2)
                with r_col1:
                    st.metric("Readiness Trend", readiness_trend["trend"])
                with r_col2:
                    st.caption(readiness_trend["summary"])

                r_df_data = {
                    "Session": [p["session_label"] for p in readiness_trend["points"]],
                    "Readiness Score (0–100)": [p["readiness_score"] for p in readiness_trend["points"]],
                }
                r_df = pd.DataFrame(r_df_data).set_index("Session")
                st.line_chart(r_df)


if __name__ == "__main__":
    main()
    