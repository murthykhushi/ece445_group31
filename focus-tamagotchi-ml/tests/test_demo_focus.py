import contextlib
import io
import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

from demo_focus import FocusScorer, MAX_RISE_PER_SEC, MAX_FALL_PER_SEC
from demo_vision import DemoVisionPipeline
from live_inference_test import (TamagotchiSerial, classify_with_hysteresis,
                                 STATE_DISTRACTED, STATE_FOCUSED, STATE_HIGHLY_FOCUSED)
from vision.contracts import LandmarkPacket


OPEN = dict(face_detected=True, perclos=.05, is_closed=0)
MISSING = dict(face_detected=False)
CLOSED = dict(face_detected=True, perclos=.6, is_closed=1)


def work_context(now):
    return dict(active_app_name='Code', last_input_at=now)


def reading_context(now):
    return dict(active_app_name='Code', last_input_at=None)


def run_scenario(scorer, face_at, seconds, fps=30, start=0.0, context_at=None):
    samples = []
    next_context_time = start
    for step in range(int(seconds * fps) + 1):
        now = start + step / fps
        if context_at is not None and now + 1e-9 >= next_context_time:
            scorer.set_desktop_context(context_at(now), now)
            next_context_time = now + .5
        samples.append(scorer.observe(face_at(now), now))
    return samples


class DemoFocusTests(unittest.TestCase):
    def test_staring_alone_never_builds_a_high_score(self):
        for app in ('Unknown', 'Code', 'Terminal', 'Google Chrome'):
            scorer = FocusScorer()
            scores = run_scenario(scorer, lambda _: OPEN, 120,
                                  context_at=lambda t: dict(active_app_name=app, last_input_at=None))
            self.assertLessEqual(max(scores), 65)
            self.assertAlmostEqual(scores[-1], 62)

    def test_high_initial_score_decays_to_uncertain_without_work(self):
        scorer = FocusScorer(85)
        run_scenario(scorer, lambda _: OPEN, 20, context_at=reading_context)
        self.assertLess(scorer.score, 65)

    def test_sustained_work_builds_high_score(self):
        for app in ('Code', 'Terminal'):
            scorer = FocusScorer()
            run_scenario(scorer, lambda _: OPEN, 15,
                         context_at=lambda t: dict(active_app_name=app, last_input_at=t))
            self.assertGreater(scorer.score, 80)
            self.assertLessEqual(scorer.score, 86)

    def test_activity_in_unknown_or_browser_app_is_not_work(self):
        for app in ('Unknown', 'Google Chrome'):
            scorer = FocusScorer()
            run_scenario(scorer, lambda _: OPEN, 30,
                         context_at=lambda t: dict(active_app_name=app, last_input_at=t))
            self.assertAlmostEqual(scorer.score, 62)

    def test_one_click_cannot_build_high_score(self):
        scorer = FocusScorer()
        run_scenario(scorer, lambda _: OPEN, 30,
                     context_at=lambda t: dict(active_app_name='Code', last_input_at=0))
        self.assertAlmostEqual(scorer.score, 62)

    def test_activity_before_app_switch_does_not_carry_over(self):
        scorer = FocusScorer()
        run_scenario(scorer, lambda _: OPEN, 20,
                     context_at=lambda t: dict(active_app_name='Google Chrome' if t < 5 else 'Code',
                                               last_input_at=min(t, 4.5)))
        self.assertAlmostEqual(scorer.score, 62)

    def test_work_credit_fades_after_input_stops(self):
        scorer = FocusScorer()
        run_scenario(scorer, lambda _: OPEN, 20, context_at=work_context)
        self.assertGreater(scorer.score, 80)
        run_scenario(scorer, lambda _: OPEN, 40, start=20,
                     context_at=lambda t: dict(active_app_name='Code', last_input_at=20))
        self.assertLess(scorer.score, 65)

    def test_reading_mode_requires_selected_app_but_not_typing(self):
        for app, expected_high in [('Code', True), ('Google Chrome', False)]:
            scorer = FocusScorer(reading_mode=True)
            run_scenario(scorer, lambda _: OPEN, 15,
                         context_at=lambda t: dict(active_app_name=app, last_input_at=None))
            self.assertEqual(scorer.score >= 80, expected_high)
        scorer = FocusScorer(work_apps=['Google Chrome'], reading_mode=True)
        run_scenario(scorer, lambda _: OPEN, 15,
                     context_at=lambda t: dict(active_app_name='google chrome', last_input_at=None))
        self.assertGreater(scorer.score, 80)

    def test_disabling_reading_mode_removes_unearned_credit(self):
        scorer = FocusScorer(reading_mode=True)
        run_scenario(scorer, lambda _: OPEN, 20, context_at=reading_context)
        scorer.set_reading_mode(False)
        run_scenario(scorer, lambda _: OPEN, 15, start=20, context_at=reading_context)
        self.assertLess(scorer.score, 65)

    def test_distracting_app_takes_priority_over_reading_and_work(self):
        scorer = FocusScorer(work_apps=['Code'], distracting_apps=['Code'], reading_mode=True)
        run_scenario(scorer, lambda _: OPEN, 20, context_at=work_context)
        self.assertAlmostEqual(scorer.score, 35, delta=1)

    def test_sustained_missing_face_falls_even_in_reading_mode(self):
        scorer = FocusScorer(85, reading_mode=True)
        scores = run_scenario(scorer, lambda _: MISSING, 9, context_at=reading_context)
        self.assertEqual(scores[15], 85)
        self.assertLess(scores[5 * 30], 55)
        self.assertLess(scores[-1], 30)

    def test_brief_blink_and_tracking_dropout_hold_score(self):
        for transient in (CLOSED, MISSING):
            scorer = FocusScorer(62)
            scores = run_scenario(scorer, lambda t: transient if 1 <= t < 1.3 else OPEN, 3)
            self.assertAlmostEqual(min(scores), 62)
            self.assertAlmostEqual(max(scores), 62)

    def test_sustained_closed_eyes_lower_score_then_recover(self):
        scorer = FocusScorer(85, reading_mode=True)
        scores = run_scenario(scorer, lambda t: CLOSED if t < 8 else OPEN, 22,
                              context_at=reading_context)
        self.assertLess(scores[7 * 30], 40)
        self.assertGreater(scores[-1], 80)
        self.assertGreater(scores[9 * 30], scores[8 * 30])

    def test_score_change_per_second_is_bounded(self):
        for fps in (5, 15, 30, 60):
            scores = run_scenario(FocusScorer(20), lambda t: OPEN if t < 8 else MISSING,
                                  18, fps, context_at=work_context)
            for previous, current in zip(scores, scores[1:]):
                self.assertLessEqual(current - previous, MAX_RISE_PER_SEC / fps + 1e-6)
                self.assertLessEqual(previous - current, MAX_FALL_PER_SEC / fps + 1e-6)
                self.assertGreaterEqual(current, 0)
                self.assertLessEqual(current, 100)

    def test_frame_rate_does_not_change_response(self):
        values = []
        for fps in (15, 30, 60):
            scorer = FocusScorer(30)
            run_scenario(scorer, lambda t: OPEN if t < 6 else MISSING, 10, fps,
                         context_at=work_context)
            values.append(scorer.score)
        self.assertLess(max(values) - min(values), 0.6)

    def test_rolling_closure_penalty_has_no_threshold_cliff(self):
        targets = []
        for fraction in (.39, .40, .41):
            scorer = FocusScorer(85)
            run_scenario(scorer, lambda _: dict(OPEN, perclos=fraction), 6)
            targets.append(scorer.target)
        self.assertLess(max(targets) - min(targets), 2)

    def test_stalled_camera_does_not_earn_work_credit(self):
        scorer = FocusScorer()
        scorer.set_desktop_context(work_context(0), 0)
        scorer.observe(OPEN, 0)
        scorer.set_desktop_context(work_context(30), 30)
        scorer.observe(OPEN, 30)
        self.assertEqual(scorer.score, 62)
        self.assertEqual(scorer.engagement, 0)

    def test_reversed_clock_is_rejected(self):
        scorer = FocusScorer()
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

    def test_stale_context_cannot_keep_high_score(self):
        scorer = FocusScorer(reading_mode=True)
        run_scenario(scorer, lambda _: OPEN, 20, context_at=reading_context)
        self.assertGreater(scorer.score, 80)
        run_scenario(scorer, lambda _: OPEN, 20, start=20)
        self.assertEqual(scorer.target, 62)
        self.assertLess(scorer.score, 65)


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
    def run_loop(self, app, reading_mode=False, duration=0, interrupt_after=None):
        import live_inference_test as demo
        now = [0.0]
        frames = [0]
        cap = Mock()
        def read_frame():
            if interrupt_after is not None and frames[0] >= interrupt_after:
                raise KeyboardInterrupt
            now[0] += .1
            frames[0] += 1
            return True, np.zeros((32, 32, 3), dtype=np.uint8)
        cap.read.side_effect = read_frame
        cap.isOpened.side_effect = lambda: frames[0] < 160
        vision = Mock()
        vision.backend.actual_backend = 'mediapipe-cpu'
        vision.process_frame.return_value = dict(OPEN, ear=.3)
        desktop = Mock()
        desktop.get_current_metrics.side_effect = lambda: dict(
            active_app_encoded=0, active_app_name=app, keystrokes=7, mouse_clicks=3,
            last_input_at=None if reading_mode else now[0])
        companion = Mock()
        with contextlib.ExitStack() as stack:
            for name, value in [('DemoVisionPipeline', vision), ('DesktopPipeline', desktop),
                                ('TamagotchiSerial', companion), ('cv2.VideoCapture', cap)]:
                stack.enter_context(patch('live_inference_test.' + name, return_value=value))
            for name in ('cv2.imshow', 'cv2.putText', 'cv2.destroyAllWindows'):
                stack.enter_context(patch('live_inference_test.' + name))
            stack.enter_context(patch('live_inference_test.cv2.waitKey', return_value=-1))
            stack.enter_context(patch('live_inference_test.time.monotonic', side_effect=lambda: now[0]))
            directory = Path(stack.enter_context(tempfile.TemporaryDirectory())) / 'run'
            argv = ['live_inference_test.py', '--mode', 'baseline', '--warmup', '1', '--log-dir', str(directory)]
            if duration:
                argv.extend(['--duration', str(duration)])
            if reading_mode:
                argv.append('--reading-mode')
            stack.enter_context(patch('sys.argv', argv))
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            demo.main()
            with (directory / 'telemetry.csv').open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertIn('cpu_machine_percent', rows[0])
            self.assertIn('system_cpu_percent', rows[0])
            self.assertNotIn('CPU_Percent', rows[0])
            summary = json.loads((directory / 'summary.json').read_text())
            self.assertGreater(summary['post_warmup_seconds'], 0)
            self.last_run_rows = rows
            self.last_run_frames = frames[0]
        cap.release.assert_called_once()
        companion.close.assert_called_once()
        desktop.close.assert_called_once()
        vision.close.assert_called_once()
        minimum_updates = 3 if duration or interrupt_after else 26
        self.assertGreaterEqual(companion.send_packet.call_count, minimum_updates)
        self.assertGreaterEqual(desktop.get_current_metrics.call_count, minimum_updates)
        desktop.reset_metrics.assert_not_called()
        return [call.args[1] for call in companion.send_packet.call_args_list]

    def test_work_activity_reaches_device(self):
        scores = self.run_loop('Code')
        self.assertGreater(scores[-1], 80)

    def test_unknown_app_does_not_earn_high_score(self):
        scores = self.run_loop('Unknown')
        self.assertLessEqual(max(scores), 65)

    def test_reading_flag_works_without_typing(self):
        scores = self.run_loop('Code', reading_mode=True)
        self.assertGreater(scores[-1], 80)

    def test_timed_run_stops_and_saves_cpu_results(self):
        self.run_loop('Code', duration=2)
        self.assertLessEqual(self.last_run_frames, 21)
        self.assertGreaterEqual(float(self.last_run_rows[-1]['elapsed_s']), 2)

    def test_ctrl_c_saves_final_partial_interval(self):
        self.run_loop('Code', interrupt_after=25)
        self.assertEqual(self.last_run_frames, 25)
        self.assertAlmostEqual(float(self.last_run_rows[-1]['elapsed_s']), 2.5)
        self.assertLess(float(self.last_run_rows[-1]['interval_s']), 1)
