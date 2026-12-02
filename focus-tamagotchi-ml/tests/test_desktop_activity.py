from collections import deque
from threading import Lock
import unittest
from unittest.mock import patch

from desktop_pipeline import DesktopPipeline


class DesktopActivityTests(unittest.TestCase):
    def setUp(self):
        # No global keyboard hooks are started in these deterministic tests.
        self.desktop = DesktopPipeline.__new__(DesktopPipeline)
        self.desktop.window_sec = 60
        self.desktop.keystrokes = deque()
        self.desktop.mouse_clicks = deque()
        self.desktop.lock = Lock()
        self.desktop.app_encoder = {'Code': 2}
        self.desktop.get_active_app = lambda: 'Code'

    def test_activity_timestamp_tracks_keys_and_mouse_without_contents(self):
        with patch('desktop_pipeline.time.monotonic', return_value=10):
            self.desktop.on_press('private key contents')
        with patch('desktop_pipeline.time.monotonic', return_value=12):
            self.desktop.on_click(0, 0, None, True)
        with patch('desktop_pipeline.time.monotonic', return_value=13):
            metrics = self.desktop.get_current_metrics()
        self.assertEqual(metrics['last_input_at'], 12)
        self.assertEqual(metrics['keystrokes'], 1)
        self.assertEqual(metrics['mouse_clicks'], 1)
        self.assertEqual(metrics['active_app_name'], 'Code')
        self.assertEqual(list(self.desktop.keystrokes), [10])

    def test_old_counts_expire_without_fabricating_recent_activity(self):
        self.desktop.keystrokes.extend([1, 2])
        with patch('desktop_pipeline.time.monotonic', return_value=63):
            metrics = self.desktop.get_current_metrics()
        self.assertEqual(metrics['keystrokes'], 0)
        self.assertIsNone(metrics['last_input_at'])

    def test_mouse_release_is_not_new_activity(self):
        with patch('desktop_pipeline.time.monotonic', return_value=5):
            self.desktop.on_click(0, 0, None, False)
            metrics = self.desktop.get_current_metrics()
        self.assertIsNone(metrics['last_input_at'])
