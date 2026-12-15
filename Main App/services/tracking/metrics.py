import streamlit as st
import time
from services.config.workout_config import METRICS_FIELDS
from services.persistence.exercise_repository import add_exercise


def sync_readiness_update(context, exercise: str, workout_active: bool = False):
    """
    Syncs the latest deterministic camera readiness result from the active
    WebRTC video processor into Streamlit session_state without interfering
    with workout metrics or persistence.
    """
    if not context or not hasattr(context, "state") or not context.state.playing:
        st.session_state["camera_preview_active"] = False
        st.session_state["camera_readiness"] = None
        return None

    st.session_state["camera_preview_active"] = True
    processor = getattr(context, "video_processor", None)
    if not processor:
        return None

    if st.session_state.get("pending_detector_reset"):
        processor.reset_detectors()
        st.session_state["pending_detector_reset"] = False

    processor.set_workout_active(workout_active)
    if exercise:
        processor.set_exercise(exercise)

    readiness = processor.get_latest_readiness()
    st.session_state["camera_readiness"] = readiness
    return readiness


def sync_metrics_update(context):
    if not context or not hasattr(context, "state") or not context.state.playing:
        return
    
    processor = getattr(context, "video_processor", None)

    if not processor:
        return 
    
    exercise = st.session_state.get("exercise_type")

    if not exercise:
        return

    if st.session_state.get("pending_detector_reset"):
        processor.reset_detectors()
        st.session_state["pending_detector_reset"] = False

    processor.set_workout_active(True)
    processor.set_exercise(exercise)
    st.session_state["camera_preview_active"] = True
    st.session_state["camera_readiness"] = processor.get_latest_readiness()
    latest_metrics = processor.get_latest_metrics()

    if not latest_metrics:
        return
    
    reps = latest_metrics.get("reps", 0)

    if reps is None:
        reps = 0
        
    st.session_state.reps = reps

    fields = METRICS_FIELDS.get(exercise)

    if not fields:
        return 

    for key, default in fields.items():
        st.session_state[key] = latest_metrics.get(key, default)

    user_id = st.session_state.get("user_id", 0)
    active_session_id = st.session_state.get("active_session_id")
    if user_id and active_session_id:
        from services.tracking.movement_service import get_movement_service
        get_movement_service().process_frame_metrics(
            exercise=exercise,
            metrics=latest_metrics,
            user_id=user_id,
            session_id=active_session_id
        )

    reps_per_set = st.session_state.get("reps_per_set", 0)
    target_sets = st.session_state.get("target_sets", 0)

    if reps is not None and reps_per_set > 0 and target_sets > 0:
        sets_completed = reps // reps_per_set
        current_set_reps = reps % reps_per_set
        workout_completed = sets_completed >= target_sets 
    else:
        sets_completed = 0
        current_set_reps = 0
        workout_completed = False

    st.session_state.sets_completed = sets_completed
    st.session_state.current_set_reps = current_set_reps
    st.session_state.workout_completed = workout_completed

    last_saved_sets = st.session_state.get("last_saved_sets_completed", 0)

    if target_sets > 0 and reps_per_set > 0 and sets_completed > last_saved_sets:
        newly_completed = sets_completed - last_saved_sets
        now_ts = time.time()
        started_at = st.session_state.get("set_cycle_started_at", now_ts)
        time_taken = now_ts - started_at
        user_id = st.session_state.get("user_id", 0)
        active_session_id = st.session_state.get("active_session_id")

        add_exercise(user_id, exercise, newly_completed * reps_per_set, newly_completed, int(time_taken), session_id=active_session_id)

        if st.session_state.get("voice_pipeline"):
            result = st.session_state.voice_pipeline.process_event(
                event="set_completed",
                exercise=exercise,
                metrics=latest_metrics,
            )

            if result:
                st.session_state.audio_to_play, st.session_state.coach_feedback = result

        st.session_state.set_cycle_started_at = now_ts
        st.session_state.last_saved_sets_completed = sets_completed

    if workout_completed and not st.session_state.get("last_notified_workout_complete", False):
        st.session_state.last_notified_workout_complete = True

        if st.session_state.get("voice_pipeline"):
            result = st.session_state.voice_pipeline.process_event(
                event="workout_completed",
                exercise=exercise,
                metrics=latest_metrics,
            )

            if result:
                st.session_state.audio_to_play, st.session_state.coach_feedback = result
                
    pose_detected = latest_metrics.get("pose_detected", True)
    
    if not pose_detected and st.session_state.get("voice_pipeline"):
        result = st.session_state.voice_pipeline.process_event(
            event="no_pose_detected",
            exercise=exercise,
            metrics={"issue": "No pose detected! Please step into the camera frame."},
        )
    
        if result:
            st.session_state.audio_to_play, st.session_state.coach_feedback = result

    if st.session_state.get("voice_pipeline"):
        result = st.session_state.voice_pipeline.process_event(
            event="ongoing_form_check",
            exercise=exercise,
            metrics=latest_metrics,
        )
        
        if result:
            st.session_state.audio_to_play, st.session_state.coach_feedback = result
