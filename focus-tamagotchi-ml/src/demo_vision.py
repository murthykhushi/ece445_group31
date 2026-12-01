"""Isolated legacy features for the demo's existing six-feature focus model.

The frame-count closure proxy here is not the v2 timestamp-based metric. Keeping
this adapter separate lets the hardware demo use its existing trained artifact.
"""
from collections import deque
from pathlib import Path
import time

from vision.config import Calibration
from vision.contracts import FramePacket
from vision.geometry import Geometry


class DemoVisionPipeline:
    def __init__(self, mode='optimized', perclos_window_sec=15, backend_instance=None):
        self.window_sec = perclos_window_sec
        self.history = deque()
        self.geometry = Geometry(Calibration())
        self.seq = 0
        if backend_instance is not None:
            self.backend = backend_instance
        else:
            from vision.backends.mediapipe_backend import MediaPipeBackend
            root = Path(__file__).resolve().parents[1]
            candidates = [root / 'models/face_landmarker.task', root / 'face_landmarker.task',
                          root / 'src/face_landmarker.task']
            path = next((p for p in candidates if p.is_file()), candidates[0])
            try:
                self.backend = MediaPipeBackend(path, gpu=mode == 'optimized')
            except Exception as exc:
                if mode == 'baseline':
                    raise
                print(f'[Vision] GPU unavailable ({exc}); demo falling back to CPU.')
                self.backend = MediaPipeBackend(path, gpu=False)
        print(f'[Vision] Actual demo backend: {self.backend.actual_backend}')

    def process_frame(self, image):
        self.seq += 1
        now = time.monotonic()
        packet = self.backend.infer(FramePacket(self.seq, now, image, now))
        height, width = image.shape[:2]
        measured, _ = self.geometry.measure(packet, width, height, now)
        eyes = measured['ear_left'], measured['ear_right']
        detected = all(value is not None for value in eyes)
        ear = sum(eyes) / 2 if detected else 0.0
        closed = int(ear < 0.21) if detected else 0
        if detected:
            self.history.append((now, closed))
        else:
            self.history.clear()  # Do not reuse pre-gap eye evidence.
        while self.history and self.history[0][0] <= now - self.window_sec:
            self.history.popleft()
        fraction = sum(value for _, value in self.history) / len(self.history) if self.history else 0.0
        return dict(ear=ear, perclos=fraction, is_closed=closed, face_detected=detected)

    def close(self):
        self.backend.close()
