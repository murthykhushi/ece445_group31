import contextlib
import io
import unittest
from unittest.mock import Mock, mock_open, patch

import numpy as np

from demo_focus import FocusScorer, MAX_RISE_PER_SEC, MAX_FALL_PER_SEC
from demo_vision import DemoVisionPipeline
from live_inference_test import (TamagotchiSerial, classify_with_hysteresis,
                                 STATE_DISTRACTED, STATE_FOCUSED, STATE_HIGHLY_FOCUSED)
from vision.contracts import LandmarkPacket


OPEN = dict(face_detected=True, perclos=.05, is_closed=0)
MISSING = dict(face_detected=False)
CLOSED = dict(face_detected=True, perclos=.6, is_closed=1)


def run_scenario(scorer, face_at, seconds, fps=30, start=0.0, model=30):
    samples = []
    for step in range(int(seconds * fps) + 1):
        now = start + step / fps
        if step % (2 * fps) == 0:
            scorer.set_model_prediction(model, now)
        samples.append(scorer.observe(face_at(now), now))
    return samples


class DemoFocusTests(unittest.TestCase):
    def test_low_score_recovers_without_typing_or_high_model_prediction(self):
        scorer = FocusScorer(30)
        scores = run_scenario(scorer, lambda _: OPEN, 12, model=0)
        self.assertGreaterEqual(scores[4 * 30], 60)
        self.assertGreaterEqual(scores[-1], 80)
        self.assertEqual(classify_with_hysteresis(round(scores[-1]), STATE_FOCUSED), STATE_HIGHLY_FOCUSED)

    def test_sustained_missing_face_falls_promptly(self):
        scores = run_scenario(FocusScorer(85), lambda _: MISSING, 9)
        self.assertEqual(scores[15], 85)  # Half-second grace.
        self.assertLess(scores[5 * 30], 55)
        self.assertLess(scores[-1], 30)

    def test_short_blink_and_tracking_dropout_do_not_lower_score(self):
        for transient in (CLOSED, MISSING):
            scorer = FocusScorer(80)
            scores = run_scenario(scorer, lambda t: transient if 1 <= t < 1.3 else OPEN, 3)
            self.assertGreaterEqual(min(scores), 80)
            self.assertGreaterEqual(scores[-1], scores[29])

    def test_sustained_closed_eyes_lower_score_then_recover(self):
        scorer = FocusScorer(85)
        scores = run_scenario(scorer, lambda t: CLOSED if t < 8 else OPEN, 14)
        self.assertLess(scores[7 * 30], 40)
        self.assertGreater(scores[-1], 65)
        self.assertGreater(scores[9 * 30], scores[8 * 30])

    def test_score_change_per_second_is_bounded(self):
        for fps in (5, 15, 30, 60):
            scores = run_scenario(FocusScorer(20), lambda t: OPEN if t < 8 else MISSING, 18, fps)
            for previous, current in zip(scores, scores[1:]):
                self.assertLessEqual(current - previous, MAX_RISE_PER_SEC / fps + 1e-6)
                self.assertLessEqual(previous - current, MAX_FALL_PER_SEC / fps + 1e-6)
                self.assertGreaterEqual(current, 0)
                self.assertLessEqual(current, 100)

    def test_frame_rate_does_not_change_response(self):
        values = []
        for fps in (15, 30, 60):
            scorer = FocusScorer(30)
            run_scenario(scorer, lambda t: OPEN if t < 6 else MISSING, 10, fps)
            values.append(scorer.score)
        self.assertLess(max(values) - min(values), 0.6)

    def test_model_cannot_prevent_focus_or_hide_absence(self):
        for model in (0, 100):
            scorer = FocusScorer(70)
            run_scenario(scorer, lambda _: OPEN, 20, model=model)
            self.assertGreaterEqual(scorer.score, 80)
            self.assertLess(scorer.score, 90)
            run_scenario(scorer, lambda _: MISSING, 10, start=20, model=model)
            self.assertLess(scorer.score, 30)

    def test_rolling_closure_penalty_has_no_threshold_cliff(self):
        targets = []
        for fraction in (.39, .40, .41):
            scorer = FocusScorer(85)
            run_scenario(scorer, lambda _: dict(OPEN, perclos=fraction), 6)
            targets.append(scorer.target)
        self.assertLess(max(targets) - min(targets), 2)

    def test_long_camera_stall_does_not_invent_evidence(self):
        scorer = FocusScorer(70)
        scorer.observe(OPEN, 0)
        scorer.observe(OPEN, 30)
        self.assertEqual(scorer.score, 70)
        scorer.observe(OPEN, 30.1)
        self.assertGreater(scorer.score, 70)

    def test_invalid_prediction_and_reversed_clock_are_rejected(self):
        scorer = FocusScorer()
        with self.assertRaises(ValueError):
            scorer.set_model_prediction(float('nan'), 0)
        scorer.observe(OPEN, 1)
        with self.assertRaises(ValueError):
            scorer.observe(OPEN, .9)

    def test_override_expires_and_normal_scoring_resumes(self):
        scorer = FocusScorer()
        scorer.override(15, 0)
        run_scenario(scorer, lambda _: OPEN, 1)
        self.assertEqual(scorer.score, 15)
        run_scenario(scorer, lambda _: OPEN, 4, start=1)
        self.assertGreater(scorer.score, 30)

    def test_stale_model_prediction_expires(self):
        scorer = FocusScorer()
        scorer.set_model_prediction(100, 0)
        for step in range(181):
            scorer.observe(OPEN, step / 30)
        self.assertEqual(scorer.target, 85)


class FakeSerial:
    is_open = True

    def __init__(self):
        self.data = bytearray()
        self.written = bytearray()

    @property
    def in_waiting(self):
        return len(self.data)

    def read(self, count):
        result = bytes(self.data[:count])
        del self.data[:count]
        return result

    def write(self, data):
        self.written.extend(data)

    def flush(self):
        pass


class DemoSerialTests(unittest.TestCase):
    def setUp(self):
        self.serial = FakeSerial()
        with patch('live_inference_test.serial.Serial', return_value=self.serial), patch('live_inference_test.time.sleep'):
            self.serial.reset_input_buffer = lambda: None
            self.companion = TamagotchiSerial('fake', 115200)

    def test_hover_and_legacy_boost_events_never_send_focus_packets(self):
        self.serial.data.extend(b'EVENT:PETTING_STARTED\nEVENT:PET_BOOST:12\nEVENT:PETTING_ENDED\n')
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertIsNone(self.companion.poll_incoming_events())
        self.assertEqual(self.serial.written, b'')

    def test_split_event_is_buffered_until_complete(self):
        self.serial.data.extend(b'EVENT:PETTING_STA')
        with contextlib.redirect_stdout(io.StringIO()) as log:
            self.companion.poll_incoming_events()
            self.assertEqual(log.getvalue(), '')
            self.serial.data.extend(b'RTED\n')
            self.companion.poll_incoming_events()
        self.assertIn('EVENT:PETTING_STARTED', log.getvalue())
        self.assertEqual(self.serial.written, b'')

    def test_focus_packet_checksum_and_bounds(self):
        self.companion.send_packet(0, 110)
        payload, checksum = bytes(self.serial.written).strip().split(b'*')
        value = 0
        for byte in payload[1:]:
            value ^= byte
        self.assertEqual(payload, b'$GF,0,100')
        self.assertEqual(int(checksum, 16), value)

    def test_stm32_errors_and_status_are_visible(self):
        self.serial.data.extend(b'ERR:CHECKSUM\r\nSTATUS:72:1:0\r\n')
        with contextlib.redirect_stdout(io.StringIO()) as log:
            self.companion.poll_incoming_events()
        self.assertIn('ERR:CHECKSUM', log.getvalue())
        self.assertIn('STATUS:72:1:0', log.getvalue())
        self.assertEqual(self.serial.written, b'')


class DemoVisionTests(unittest.TestCase):
    def test_missing_landmarks_reset_old_eye_history(self):
        class Backend:
            actual_backend = 'fake'
            def infer(self, frame):
                return LandmarkPacket()
            def close(self):
                self.closed = True
        backend = Backend()
        pipeline = DemoVisionPipeline(backend_instance=backend)
        pipeline.history.append((1, 1))
        result = pipeline.process_frame(np.zeros((480, 640, 3), dtype=np.uint8))
        self.assertFalse(result['face_detected'])
        self.assertEqual(len(pipeline.history), 0)
        pipeline.close()
        self.assertTrue(backend.closed)

    def test_demo_accepts_mediapipe_landmarks_and_returns_legacy_features(self):
        class Backend:
            actual_backend = 'fake'
            def infer(self, frame):
                points = np.full((478, 2), 200.0)
                eye = np.array([[100, 100], [110, 90], [130, 90], [140, 100], [130, 110], [110, 110]])
                points[[33, 160, 158, 133, 153, 144]] = eye
                points[[362, 385, 387, 263, 373, 380]] = eye + [100, 0]
                return LandmarkPacket(points=points, schema='mediapipe478')
        pipeline = DemoVisionPipeline(backend_instance=Backend())
        result = pipeline.process_frame(np.zeros((480, 640, 3), dtype=np.uint8))
        self.assertTrue(result['face_detected'])
        self.assertAlmostEqual(result['ear'], .5)
        self.assertEqual(result['is_closed'], 0)
        self.assertEqual(result['perclos'], 0)


class DemoLoopTests(unittest.TestCase):
    def test_continuous_hardware_updates_use_real_minute_counts(self):
        import live_inference_test as demo
        now = [0.0]
        frames = [0]
        cap = Mock()
        def read_frame():
            now[0] += .1
            frames[0] += 1
            return True, np.zeros((32, 32, 3), dtype=np.uint8)
        cap.read.side_effect = read_frame
        cap.isOpened.side_effect = lambda: frames[0] < 100
        model = Mock()
        model.feature_names_in_ = ['ear', 'perclos', 'is_closed', 'active_app', 'keystrokes', 'mouse_clicks']
        model.predict.return_value = [30]
        vision = Mock()
        vision.process_frame.return_value = dict(OPEN, ear=.3)
        desktop = Mock()
        desktop.get_current_metrics.return_value = dict(active_app_encoded=0, keystrokes=7, mouse_clicks=3)
        companion = Mock()
        with contextlib.ExitStack() as stack:
            for name, value in [('DemoVisionPipeline', vision), ('DesktopPipeline', desktop),
                                ('TamagotchiSerial', companion), ('cv2.VideoCapture', cap),
                                ('joblib.load', model)]:
                stack.enter_context(patch('live_inference_test.' + name, return_value=value))
            for name in ('cv2.imshow', 'cv2.putText', 'cv2.destroyAllWindows'):
                stack.enter_context(patch('live_inference_test.' + name))
            stack.enter_context(patch('live_inference_test.cv2.waitKey', return_value=-1))
            stack.enter_context(patch('live_inference_test.time.monotonic', side_effect=lambda: now[0]))
            stack.enter_context(patch('live_inference_test.os.path.exists', return_value=True))
            stack.enter_context(patch('live_inference_test.open', mock_open()))
            stack.enter_context(patch('sys.argv', ['live_inference_test.py', '--mode', 'baseline']))
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            demo.main()
        self.assertGreaterEqual(companion.send_packet.call_count, 16)
        self.assertGreaterEqual(model.predict.call_count, 4)
        self.assertLessEqual(model.predict.call_count, 5)
        for call in model.predict.call_args_list:
            row = call.args[0].iloc[0]
            self.assertEqual(row['keystrokes'], 7)
            self.assertEqual(row['mouse_clicks'], 3)
        desktop.reset_metrics.assert_not_called()
        sent = [call.args[1] for call in companion.send_packet.call_args_list]
        self.assertGreaterEqual(sent[-1], 80)
        self.assertTrue(all(a <= b for a, b in zip(sent, sent[1:])))
        for call in companion.send_packet.call_args_list:
            self.assertEqual(call.args[0], STATE_HIGHLY_FOCUSED if call.args[1] >= 80 else STATE_FOCUSED)
