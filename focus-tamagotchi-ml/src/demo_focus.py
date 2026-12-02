"""Time-based scoring for the hardware demo; all tuning is in seconds/points.

Face and eye measurements are behavioral cues, not a measurement of attention.
High scores require selected task context plus sustained activity, or explicit reading mode.
"""
import math

POLL_INTERVAL_SEC = 0.5  # Desktop context cadence; score updates every camera frame.
DEMO_OVERRIDE_SEC = 2.0
OUTPUT_INTERVAL_SEC = 0.5
PERCLOS_WINDOW_SEC = 15.0
UNCERTAIN_TARGET = 62.0
WORK_TARGET = 86.0
OFF_TASK_TARGET = 35.0
DEFAULT_WORK_APPS = ('Code', 'Terminal')
CONTEXT_TTL_SEC = 2.0
ACTIVITY_RECENCY_SEC = 10.0
ENGAGEMENT_BUILD_SEC = 8.0
ENGAGEMENT_FADE_SEC = 12.0
DISTRACTED_TARGET = 15.0
MISSING_GRACE_SEC = 0.75
BLINK_GRACE_SEC = 0.60
CLOSED_RAMP_SEC = 1.40
RISE_TAU_SEC = 2.5
FALL_TAU_SEC = 3.0
MAX_RISE_PER_SEC = 8.0
MAX_FALL_PER_SEC = 8.0
MAX_OBSERVATION_GAP_SEC = 2.0


def _clamp(value, lo, hi):
    return min(hi, max(lo, value))


def _ramp(value, low, high):
    """Smooth continuous transition: no penalty cliff at one threshold."""
    t = _clamp((value - low) / (high - low), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


class FocusScorer:
    def __init__(self, initial_score=UNCERTAIN_TARGET, work_apps=DEFAULT_WORK_APPS,
                 distracting_apps=(), reading_mode=False):
        self.score = _clamp(float(initial_score), 0.0, 100.0)
        self.target = self.score
        self.reason = 'Starting'
        self.last_time = None
        self.missing_since = None
        self.closed_since = None
        self.visible_since = None
        self.work_apps = {app.strip().casefold() for app in work_apps if app.strip()}
        self.distracting_apps = {app.strip().casefold() for app in distracting_apps if app.strip()}
        self.reading_mode = reading_mode
        self.context_at = None
        self.app_since = None
        self.active_app = ''
        self.last_input_at = None
        self.work_input_seconds = set()
        self.engagement = 0.0
        self.override_until = None

    def set_desktop_context(self, metrics, now):
        app = str(metrics.get('active_app_name', '')).strip().casefold()
        if app != self.active_app or self.context_at is None or now - self.context_at > CONTEXT_TTL_SEC:
            self.app_since = now
            self.engagement = 0.0
            self.work_input_seconds.clear()
        self.active_app, self.context_at = app, now
        self.last_input_at = metrics.get('last_input_at')
        if self.last_input_at is not None and self.app_since <= self.last_input_at <= now:
            self.work_input_seconds.add(int(self.last_input_at))
        self.work_input_seconds = {second for second in self.work_input_seconds if second > now - 15}

    def set_reading_mode(self, enabled):
        if bool(enabled) != self.reading_mode:
            self.engagement = 0.0
        self.reading_mode = bool(enabled)

    def _task_target(self, face, now, dt):
        if self.context_at is None or now - self.context_at > CONTEXT_TTL_SEC:
            self.engagement = 0.0
            return UNCERTAIN_TARGET, 'Task context unavailable'
        if self.active_app in self.distracting_apps:
            self.engagement = 0.0
            return OFF_TASK_TARGET, 'Selected distracting app'
        if self.active_app not in self.work_apps:
            self.engagement = 0.0
            return UNCERTAIN_TARGET, 'App not selected for this task'

        recent_activity = (self.last_input_at is not None
                           and self.app_since <= self.last_input_at <= now
                           and now - self.last_input_at <= ACTIVITY_RECENCY_SEC
                           and len(self.work_input_seconds) >= 2)
        eligible = self.reading_mode or recent_activity
        visible_open = face['face_detected'] and not face['is_closed']
        if eligible:
            if visible_open:
                self.engagement = min(1.0, self.engagement + dt / ENGAGEMENT_BUILD_SEC)
        else:
            self.engagement = max(0.0, self.engagement - dt / ENGAGEMENT_FADE_SEC)
        reason = ('Reading in selected work app' if self.reading_mode else
                  'Sustained work activity' if recent_activity else 'Work app; waiting for activity')
        return UNCERTAIN_TARGET + (WORK_TARGET - UNCERTAIN_TARGET) * self.engagement, reason

    def override(self, score, now, duration=DEMO_OVERRIDE_SEC):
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
            self.engagement = 0.0
            dt = 0.0

        task_target, task_reason = self._task_target(face, now, dt)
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
            fraction = _clamp(float(face['perclos']), 0.0, 1.0)
            # Require history before using the rolling fraction after startup/loss.
            history_weight = _ramp(now - self.visible_since, 2.0, 5.0)
            fatigue_penalty = 20.0 * _ramp(fraction, 0.15, 0.65) * history_weight
            attentive = task_target - fatigue_penalty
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
                self.target, self.reason = attentive, task_reason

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
