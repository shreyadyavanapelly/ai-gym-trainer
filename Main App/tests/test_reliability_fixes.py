import os
import sqlite3
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

APP_DIR = Path(__file__).resolve().parent.parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))


def _ensure_stub_modules():
    """Provides lightweight stubs if optional runtime packages are absent in a bare test env."""
    if "streamlit" not in sys.modules:
        st_stub = types.ModuleType("streamlit")
        st_stub.session_state = {}
        st_stub.secrets = {}
        st_stub.cache_resource = lambda fn: fn
        st_stub.fragment = lambda **kwargs: (lambda fn: fn)
        st_stub.markdown = lambda *a, **k: None
        st_stub.audio = lambda *a, **k: None
        sys.modules["streamlit"] = st_stub

    if "gtts" not in sys.modules:
        gtts_stub = types.ModuleType("gtts")

        class _DummyTTS:
            def __init__(self, *a, **k):
                pass

            def write_to_fp(self, buf):
                buf.write(b"ID3")

        gtts_stub.gTTS = _DummyTTS
        sys.modules["gtts"] = gtts_stub


_ensure_stub_modules()


class TestAudioPlaybackState(unittest.TestCase):
    def test_autoplay_audio_handles_empty_and_valid_bytes(self):
        from services.coaching.voice_pipeline import autoplay_audio

        with patch("services.coaching.voice_pipeline.st") as mock_st:
            self.assertFalse(autoplay_audio(None))
            self.assertFalse(autoplay_audio(b""))
            mock_st.audio.assert_not_called()

            self.assertTrue(autoplay_audio(b"fake-mp3-bytes"))
            mock_st.audio.assert_called_once_with(
                b"fake-mp3-bytes", format="audio/mp3", autoplay=True
            )

    def test_audio_to_play_cleared_only_after_playback_handoff(self):
        from services.coaching.voice_pipeline import autoplay_audio

        state = {"audio_to_play": b"clip-1"}
        with patch("services.coaching.voice_pipeline.st") as mock_st:
            pending = state.get("audio_to_play")
            if pending and autoplay_audio(pending):
                state["audio_to_play"] = None

            self.assertIsNone(state["audio_to_play"])
            mock_st.audio.assert_called_once()

            # Subsequent rerun sees no audio and does not replay
            pending_next = state.get("audio_to_play")
            if pending_next and autoplay_audio(pending_next):
                state["audio_to_play"] = None
            mock_st.audio.assert_called_once()


class TestMovementSecondaryAngleAccumulator(unittest.TestCase):
    def test_squat_retains_min_back_angle_and_resets_between_reps(self):
        from services.tracking.movement_service import MovementService

        svc = MovementService()
        svc.reset(exercise="Squats", session_id="sess-1")

        recorded_batches = []
        with patch("services.tracking.movement_service.record_measurements_batch", side_effect=recorded_batches.append), \
             patch("services.tracking.movement_service.record_rep_trajectory"):
            # Rep 1: descent -> bottom depth (back_angle=108) -> lockout (back_angle=172, reps=1)
            svc.process_frame_metrics("Squats", {"reps": 0, "knee_angle": 165, "back_angle": 170}, 1, "sess-1")
            svc.process_frame_metrics("Squats", {"reps": 0, "knee_angle": 85, "back_angle": 108}, 1, "sess-1")
            svc.process_frame_metrics("Squats", {"reps": 1, "knee_angle": 170, "back_angle": 172}, 1, "sess-1")

            self.assertIsNone(svc.secondary_angle_accumulator)

            # Rep 2: shallowness / more upright (min back_angle=128) -> must not inherit 108 from Rep 1
            svc.process_frame_metrics("Squats", {"reps": 1, "knee_angle": 95, "back_angle": 128}, 1, "sess-1")
            svc.process_frame_metrics("Squats", {"reps": 2, "knee_angle": 170, "back_angle": 171}, 1, "sess-1")

        self.assertEqual(len(recorded_batches), 2)
        rep1_back = next(r["value"] for r in recorded_batches[0] if r["metric"] == "back_angle")
        rep2_back = next(r["value"] for r in recorded_batches[1] if r["metric"] == "back_angle")
        self.assertEqual(rep1_back, 108)
        self.assertEqual(rep2_back, 128)

    def test_lunge_retains_min_torso_angle_and_resets_between_reps(self):
        from services.tracking.movement_service import MovementService

        svc = MovementService()
        svc.reset(exercise="Lunges", session_id="sess-2")

        recorded_batches = []
        with patch("services.tracking.movement_service.record_measurements_batch", side_effect=recorded_batches.append), \
             patch("services.tracking.movement_service.record_rep_trajectory"):
            svc.process_frame_metrics("Lunges", {"reps": 0, "front_knee_angle": 160, "torso_angle": 168}, 1, "sess-2")
            svc.process_frame_metrics("Lunges", {"reps": 0, "front_knee_angle": 90, "torso_angle": 115}, 1, "sess-2")
            svc.process_frame_metrics("Lunges", {"reps": 1, "front_knee_angle": 165, "torso_angle": 170}, 1, "sess-2")

        rep1_torso = next(r["value"] for r in recorded_batches[0] if r["metric"] == "torso_angle")
        self.assertEqual(rep1_torso, 115)
        self.assertIsNone(svc.secondary_angle_accumulator)


class TestAdaptiveConsistencyCalculation(unittest.TestCase):
    def _run_adaptation_with_history(self, history):
        from services.tracking.adaptive_workout_service import evaluate_workout_adaptation

        empty_fp = {"has_any_baseline": False, "baselines": {}, "current_session": {}}
        empty_sym = {"supported": False}
        with patch("services.tracking.adaptive_workout_service.get_exercise_session_history", return_value=history), \
             patch("services.tracking.adaptive_workout_service.get_user_fatigue_history", return_value=[]), \
             patch("services.tracking.adaptive_workout_service.get_exercise_movement_fingerprint", return_value=empty_fp), \
             patch("services.tracking.adaptive_workout_service.get_symmetry_analysis", return_value=empty_sym):
            return evaluate_workout_adaptation(user_id=1, exercise="Squats", current_sets=3, current_reps=10)

    def test_zero_set_incomplete_session_does_not_inflate_consistency(self):
        valid_sessions = [
            {"reps": 14, "sets": 2, "session_status": "COMPLETED"},
            {"reps": 14, "sets": 2, "session_status": "COMPLETED"},
        ]
        history_with_incomplete = [
            {"reps": 4, "sets": 0, "session_status": "COMPLETED"},
            *valid_sessions,
        ]
        res_with_incomplete = self._run_adaptation_with_history(history_with_incomplete)
        res_without_incomplete = self._run_adaptation_with_history(valid_sessions)
        self.assertEqual(res_with_incomplete, res_without_incomplete)

    def test_zero_set_sessions_do_not_affect_performance_trend(self):
        valid_sessions = [
            {"reps": 20, "sets": 2, "session_status": "COMPLETED"},
            {"reps": 20, "sets": 2, "session_status": "COMPLETED"},
        ]
        # A 0-set session with low partial reps must not trigger a "Declining" trend
        history_with_zero_set = [
            {"reps": 2, "sets": 0, "session_status": "COMPLETED"},
            *valid_sessions,
        ]
        res_filtered = self._run_adaptation_with_history(history_with_zero_set)
        res_baseline = self._run_adaptation_with_history(valid_sessions)
        self.assertEqual(res_filtered["performance_trend"], "Stable ↔")
        self.assertEqual(res_filtered, res_baseline)

    def test_zero_set_sessions_do_not_satisfy_minimum_session_requirement(self):
        history = [
            {"reps": 6, "sets": 0, "session_status": "COMPLETED"},
            {"reps": 4, "sets": 0, "session_status": "ACTIVE"},
            {"reps": 20, "sets": 2, "session_status": "COMPLETED"},
        ]
        res = self._run_adaptation_with_history(history)
        self.assertFalse(res["is_ready"])
        self.assertEqual(res["session_count"], 1)
        self.assertEqual(res["performance_trend"], "Insufficient data")

    def test_missing_or_unexpected_session_statuses_handled_safely(self):
        valid_sessions = [
            {"reps": 14, "sets": 2, "session_status": "COMPLETED"},
            {"reps": 14, "sets": 2, "session_status": "COMPLETED"},
        ]
        history_with_invalid_statuses = [
            {"reps": 30, "sets": 3},  # missing session_status
            {"reps": 30, "sets": 3, "session_status": None},
            {"reps": 30, "sets": 3, "session_status": ""},
            {"reps": 30, "sets": 3, "session_status": "ACTIVE"},
            {"reps": 30, "sets": 3, "session_status": "CANCELLED"},
            {"reps": 30, "sets": 3, "session_status": 123},
            {"reps": 30, "sets": "bad", "session_status": "COMPLETED"},
            *valid_sessions,
        ]
        res_filtered = self._run_adaptation_with_history(history_with_invalid_statuses)
        res_expected = self._run_adaptation_with_history(valid_sessions)
        self.assertEqual(res_filtered, res_expected)

    def test_all_zero_set_history_returns_insufficient_data(self):
        history = [
            {"reps": 5, "sets": 0, "session_status": "COMPLETED"},
            {"reps": 3, "sets": 0, "session_status": "ACTIVE"},
        ]
        res = self._run_adaptation_with_history(history)
        self.assertFalse(res["is_ready"])
        self.assertEqual(res["session_count"], 0)
        self.assertEqual(res["readiness_score"], 50)
        self.assertEqual(res["performance_trend"], "Insufficient data")
        self.assertEqual(res["recommendation"], "MAINTAIN CURRENT DIFFICULTY")

    def test_recent_invalid_sessions_do_not_crowd_out_latest_five_valid_sessions_sqlite(self):
        from services.tracking.adaptive_workout_service import (
            evaluate_workout_adaptation,
            get_exercise_session_history,
        )

        conn = sqlite3.connect(":memory:")
        conn.row_factory = sqlite3.Row
        conn.executescript("""
            CREATE TABLE users (id INTEGER PRIMARY KEY, username TEXT);
            CREATE TABLE workout_sessions (
                session_id TEXT PRIMARY KEY,
                user_id INTEGER,
                start_time TEXT,
                end_time TEXT,
                duration REAL,
                status TEXT,
                total_exercises INTEGER,
                total_repetitions INTEGER,
                created_at TEXT
            );
            CREATE TABLE exercises (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER,
                exercise_name TEXT,
                reps INTEGER,
                sets INTEGER,
                time INTEGER,
                session_id TEXT,
                created_at TEXT
            );
            INSERT INTO users (id, username) VALUES (1, 'tester');
        """)

        # Insert 6 older valid COMPLETED sessions (v1 oldest .. v6 newest valid)
        valid_records = [
            ("v1", "2026-01-01 10:00:00", 10, 1),  # 6th oldest -> should drop outside latest 5 valid
            ("v2", "2026-01-02 10:00:00", 28, 3),
            ("v3", "2026-01-03 10:00:00", 29, 3),
            ("v4", "2026-01-04 10:00:00", 30, 3),
            ("v5", "2026-01-05 10:00:00", 30, 3),
            ("v6", "2026-01-06 10:00:00", 32, 3),  # latest valid (volume increased vs v5 -> Improving)
        ]
        for sid, ts, reps, sets in valid_records:
            conn.execute(
                "INSERT INTO workout_sessions (session_id, user_id, start_time, status, created_at) VALUES (?, 1, ?, 'COMPLETED', ?)",
                (sid, ts, ts),
            )
            conn.execute(
                "INSERT INTO exercises (user_id, exercise_name, reps, sets, time, session_id, created_at) VALUES (1, 'Squats', ?, ?, 120, ?, ?)",
                (reps, sets, sid, ts),
            )

        # Insert 6 more-recent invalid sessions (ACTIVE, sets=0, CANCELLED, unlinked NULL session_id)
        invalid_records = [
            ("inv1", "2026-01-07 10:00:00", "COMPLETED", 4, 0),
            ("inv2", "2026-01-08 10:00:00", "ACTIVE", 25, 3),
            ("inv3", "2026-01-09 10:00:00", "CANCELLED", 20, 2),
            ("inv4", "2026-01-10 10:00:00", "COMPLETED", 2, 0),
            ("inv5", "2026-01-11 10:00:00", "ACTIVE", 5, 0),
        ]
        for sid, ts, status, reps, sets in invalid_records:
            conn.execute(
                "INSERT INTO workout_sessions (session_id, user_id, start_time, status, created_at) VALUES (?, 1, ?, ?, ?)",
                (sid, ts, status, ts),
            )
            conn.execute(
                "INSERT INTO exercises (user_id, exercise_name, reps, sets, time, session_id, created_at) VALUES (1, 'Squats', ?, ?, 60, ?, ?)",
                (reps, sets, sid, ts),
            )
        conn.execute(
            "INSERT INTO exercises (user_id, exercise_name, reps, sets, time, session_id, created_at) VALUES (1, 'Squats', 15, 2, 60, NULL, '2026-01-12 10:00:00')"
        )

        empty_fp = {"has_any_baseline": False, "baselines": {}, "current_session": {}}
        empty_sym = {"supported": False}

        try:
            with patch("services.tracking.adaptive_workout_service._get_connection", return_value=conn), \
                 patch("services.tracking.adaptive_workout_service.get_user_fatigue_history", return_value=[]), \
                 patch("services.tracking.adaptive_workout_service.get_exercise_movement_fingerprint", return_value=empty_fp), \
                 patch("services.tracking.adaptive_workout_service.get_symmetry_analysis", return_value=empty_sym):
                # Default raw query preserves unfiltered behavior
                raw_default = get_exercise_session_history(1, "Squats", limit=5)
                self.assertEqual(len(raw_default), 5)
                self.assertTrue(all(r["session_id"] in {"inv2", "inv3", "inv4", "inv5", None} for r in raw_default))

                # Adaptive evaluation retrieves all 5 latest valid completed sessions (v6..v2)
                res = evaluate_workout_adaptation(user_id=1, exercise="Squats", current_sets=3, current_reps=10)
        finally:
            conn.close()

        self.assertTrue(res["is_ready"])
        self.assertEqual(res["session_count"], 5)
        self.assertEqual(res["performance_trend"], "Improving ↗")


class TestEnvLoading(unittest.TestCase):
    def test_dotenv_loaded_without_overriding_existing_env(self):
        try:
            from dotenv import load_dotenv
        except ImportError:
            self.skipTest("python-dotenv not installed")

        with tempfile.TemporaryDirectory() as tmp:
            env_file = Path(tmp) / ".env"
            env_file.write_text("GROQ_API_KEY=from_dotenv_file\n", encoding="utf-8")

            with patch.dict(os.environ, {}, clear=False):
                os.environ.pop("GROQ_API_KEY", None)
                load_dotenv(dotenv_path=env_file, override=False)
                self.assertEqual(os.environ.get("GROQ_API_KEY"), "from_dotenv_file")

            with patch.dict(os.environ, {"GROQ_API_KEY": "explicit_env_val"}, clear=False):
                load_dotenv(dotenv_path=env_file, override=False)
                self.assertEqual(os.environ.get("GROQ_API_KEY"), "explicit_env_val")


if __name__ == "__main__":
    unittest.main()
