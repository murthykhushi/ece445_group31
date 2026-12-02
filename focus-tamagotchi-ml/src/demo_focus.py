"""Time-based scoring for the hardware demo; all tuning is in seconds/points.

Face and eye measurements are behavioral cues, not a measurement of attention.
App choice and input activity only influence the bounded model adjustment.
"""
import math

POLL_INTERVAL_SEC = 2.0  # Model prediction cadence; score updates every camera frame.
OUTPUT_INTERVAL_SEC = 0.5
PERCLOS_WINDOW_SEC = 15.0
ATTENTIVE_TARGET = 85.0
DISTRACTED_TARGET = 15.0
MISSING_GRACE_SEC = 0.75
BLINK_GRACE_SEC = 0.60
CLOSED_RAMP_SEC = 1.40
RISE_TAU_SEC = 2.5
FALL_TAU_SEC = 3.0
MAX_RISE_PER_SEC = 8.0
MAX_FALL_PER_SEC = 8.0
MAX_OBSERVATION_GAP_SEC = 2.0
MODEL_TTL_SEC = 5.0
MODEL_MAX_ADJUSTMENT = 4.0


def _clamp(value, lo, hi):
    return min(hi, max(lo, value))


def _ramp(value, low, high):
    """Smooth continuous transition: no penalty cliff at one threshold."""
    t = _clamp((value - low) / (high - low), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


class FocusScorer:
    def __init__(self, initial_score=70.0):
        self.score = _clamp(float(initial_score), 0.0, 100.0)
        self.target = self.score
        self.reason = 'Starting'
        self.last_time = None
        self.missing_since = None
        self.closed_since = None
        self.visible_since = None
        self.model_score = None
        self.model_at = None
        self.override_until = None

    def set_model_prediction(self, score, now):
        score = float(score)
        if not math.isfinite(score):
            raise ValueError('Focus model returned a non-finite score')
        self.model_score = _clamp(score, 0.0, 100.0)
        self.model_at = now

    def override(self, score, now, duration=POLL_INTERVAL_SEC):
        self.score = _clamp(float(score), 0.0, 100.0)
        self.target = self.score
        self.override_until = now + duration

    def observe(self, face, now):
        """Call once per frame with a monotonic timestamp, including missing faces."""
        if not math.isfinite(now):
            raise ValueError('Observation timestamp must be finite')
        if self.last_time is not None and now < self.last_time:
            raise ValueError('Observation timestamps must be monotonic')
        dt = 0.0 if self.last_time is None else now - self.last_time
        self.last_time = now
        if dt > MAX_OBSERVATION_GAP_SEC:
            # A stalled camera provides no evidence about the unseen interval.
            self.missing_since = self.closed_since = self.visible_since = None
            dt = 0.0

        if not face['face_detected']:
            self.closed_since = self.visible_since = None
            if self.missing_since is None:
                self.missing_since = now
            if now - self.missing_since <= MISSING_GRACE_SEC:
                self.target, self.reason = self.score, 'Brief tracking loss'
            else:
                self.target, self.reason = DISTRACTED_TARGET, 'Face not visible'
        else:
            self.missing_since = None
            if self.visible_since is None:
                self.visible_since = now
            adjustment = 0.0
            if self.model_at is not None and now - self.model_at <= MODEL_TTL_SEC:
                adjustment = MODEL_MAX_ADJUSTMENT * (self.model_score - 50.0) / 50.0
            fraction = _clamp(float(face['perclos']), 0.0, 1.0)
            # Require history before using the rolling fraction after startup/loss.
            history_weight = _ramp(now - self.visible_since, 2.0, 5.0)
            fatigue_penalty = 20.0 * _ramp(fraction, 0.15, 0.65) * history_weight
            attentive = ATTENTIVE_TARGET + adjustment - fatigue_penalty
            if face['is_closed']:
                if self.closed_since is None:
                    self.closed_since = now
                closed_for = now - self.closed_since
                if closed_for <= BLINK_GRACE_SEC:
                    self.target, self.reason = self.score, 'Blink grace'
                else:
                    severity = _ramp(closed_for, BLINK_GRACE_SEC,
                                     BLINK_GRACE_SEC + CLOSED_RAMP_SEC)
                    self.target = attentive + severity * (DISTRACTED_TARGET - attentive)
                    self.reason = 'Eyes held closed'
            else:
                self.closed_since = None
                self.target, self.reason = attentive, 'Eyes open / face visible'

        if self.override_until is not None and now < self.override_until:
            self.target, self.reason = self.score, 'Demo override'
            return self.score

        # Exponential response plus a rate limit, integrated in small time steps
        # so 15/30/60 FPS and uneven frame delivery give the same behavior.
        remaining = dt
        while remaining > 1e-9:
            step = min(remaining, 0.01)
            tau = RISE_TAU_SEC if self.target >= self.score else FALL_TAU_SEC
            change = (self.target - self.score) * (1.0 - math.exp(-step / tau))
            self.score += _clamp(change, -MAX_FALL_PER_SEC * step, MAX_RISE_PER_SEC * step)
            remaining -= step
        self.score = _clamp(self.score, 0.0, 100.0)
        return self.score
