"""
Live Focus Inference & Hardware Telemetry (live_inference_test.py)

Capabilities:
- Updates focus continuously from sustained face/eye evidence, with brief blink
  and tracking-loss grace periods and bounded changes per second.
- Neutral visible activity targets 62; sustained activity in selected work apps
  builds toward 86. Reading mode explicitly permits quiet work in selected apps.
- Eyes only apply fatigue/absence penalties. The legacy model is not used.
- Classifies scores into 4 hysteresis-buffered behavioral states:
  [0] Highly Focused (>=80) | [1] Focused (60-79) | [2] Distracted (30-59) | [3] Highly Distracted (<30)
- Bi-directional UART: Streams `$GF,<state>,<score>*<checksum>\n` packets to the MCU and
  logs upstream hover events. Petting controls the servo on the MCU only.
- Logs CPU/RAM/latency metrics every 1s to `telemetry_<mode>.csv`.

Usage:
  python live_inference_test.py [--mode {optimized,baseline}] [--port PORT]

Examples:
  python live_inference_test.py
  python live_inference_test.py --mode baseline --port COM4
  python live_inference_test.py --port /dev/cu.usbserial-0001

OpenCV Window Hotkeys:
  [1] Force State 0 (Score: 92)   [3] Force State 2 (Score: 45)
  [2] Force State 1 (Score: 72)   [4] Force State 3 (Score: 15)
  [r] Toggle reading mode for selected work apps
  [q] Quit and safely close serial/CSV logs
"""

import cv2
import time
import psutil
import csv
import argparse
import serial

from demo_vision import DemoVisionPipeline
from demo_focus import (FocusScorer, POLL_INTERVAL_SEC, OUTPUT_INTERVAL_SEC,
                        PERCLOS_WINDOW_SEC, DEFAULT_WORK_APPS)
from desktop_pipeline import DesktopPipeline

# Configuration
LOG_INTERVAL_SEC = 1.0

# Serial Configuration
SERIAL_PORT = "COM3"     # Update to your ESP32/STM32 port (e.g., "COM3" or "/dev/cu.usbserial-0001")
BAUD_RATE = 115200

# Four Behavioral States
STATE_HIGHLY_FOCUSED = 0     # S >= 80
STATE_FOCUSED = 1            # 60 <= S < 80
STATE_DISTRACTED = 2         # 30 <= S < 60
STATE_HIGHLY_DISTRACTED = 3  # S < 30

STATE_NAMES = {
    STATE_HIGHLY_FOCUSED: "Highly Focused (^ w ^)",
    STATE_FOCUSED: "Focused (O w O)",
    STATE_DISTRACTED: "Distracted (- _ -)",
    STATE_HIGHLY_DISTRACTED: "Highly Distracted (> n <)",
}


def classify_with_hysteresis(score: float, prev_state: int) -> int:
    """
    Implements Behavioral Classification with a 5-point hysteresis margin
    to prevent rapid state flipping when the score hovers near 80, 60, or 30.
    """
    if prev_state == STATE_HIGHLY_FOCUSED:
        if score >= 75:
            return STATE_HIGHLY_FOCUSED
        elif score >= 60:
            return STATE_FOCUSED
        elif score >= 30:
            return STATE_DISTRACTED
        return STATE_HIGHLY_DISTRACTED

    elif prev_state == STATE_FOCUSED:
        if score >= 80:
            return STATE_HIGHLY_FOCUSED
        elif score >= 55:
            return STATE_FOCUSED
        elif score >= 30:
            return STATE_DISTRACTED
        return STATE_HIGHLY_DISTRACTED

    elif prev_state == STATE_DISTRACTED:
        if score >= 80:
            return STATE_HIGHLY_FOCUSED
        elif score >= 60:
            return STATE_FOCUSED
        elif score >= 25:
            return STATE_DISTRACTED
        return STATE_HIGHLY_DISTRACTED

    else:  # STATE_HIGHLY_DISTRACTED
        if score >= 80:
            return STATE_HIGHLY_FOCUSED
        elif score >= 60:
            return STATE_FOCUSED
        elif score >= 35:
            return STATE_DISTRACTED
        return STATE_HIGHLY_DISTRACTED


class TamagotchiSerial:
    """Bi-directional UART manager for $GF packets and upstream HC-SR04 petting events."""
    def __init__(self, port: str, baud: int):
        self.ser = None
        self._receive_buffer = bytearray()
        try:
            self.ser = serial.Serial(port, baud, timeout=0)
            print(f"[Serial] Connected to {port}. Waiting 2s for board boot...")
            time.sleep(2.0)
            self.ser.reset_input_buffer()
        except serial.SerialException as e:
            print(f"[Serial Warning] Could not open {port}: {e}")
            print("[Serial Warning] Running in offline/host-only mode.\n")

    def poll_incoming_events(self):
        """Drain complete event lines without changing focus or blocking the camera."""
        if not (self.ser and self.ser.is_open):
            return
        try:
            self._receive_buffer.extend(self.ser.read(self.ser.in_waiting))
            while b"\n" in self._receive_buffer:
                raw, _, remaining = self._receive_buffer.partition(b"\n")
                self._receive_buffer = bytearray(remaining)
                line = raw.decode("utf-8", errors="ignore").strip()
                if line.startswith("EVENT:PET_BOOST:"):
                    print("  <- [Board] Ignoring legacy pet score boost; update firmware for hover-only wagging.")
                elif line.startswith("EVENT:"):
                    print(f"  <- [ESP32 Event] {line}")
                elif line.startswith(("ACK:", "NACK:", "ERR:", "STATUS:")):
                    print(f"  <- [Board] {line}")
            if len(self._receive_buffer) > 4096:
                self._receive_buffer.clear()
        except serial.SerialException as e:
            print(f"[Serial Read Warning] {e}")

    def send_packet(self, state_id: int, score: float):
        clamped_score = max(0, min(100, int(round(score))))
        payload = f"GF,{state_id},{clamped_score}"
        
        checksum = 0
        for ch in payload:
            checksum ^= ord(ch)
        
        packet = f"${payload}*{checksum:02X}\n"
        if self.ser and self.ser.is_open:
            try:
                self.ser.write(packet.encode("utf-8"))
                self.ser.flush()
            except serial.SerialException as e:
                print(f"[Serial Error] {e}")

    def close(self):
        if self.ser and self.ser.is_open:
            self.send_packet(STATE_FOCUSED, 70)
            time.sleep(0.1)
            self.ser.close()


def main():
    parser = argparse.ArgumentParser(description="Live Focus Inference")
    parser.add_argument('--mode', choices=['baseline', 'optimized'], default='optimized',
                        help="Choose 'baseline' (CPU only) or 'optimized' (GPU accelerated)")
    parser.add_argument('--port', default=SERIAL_PORT,
                        help=f"Serial port for ESP32/STM32 (default: {SERIAL_PORT})")
    parser.add_argument('--work-app', action='append', dest='work_apps',
                        help='Repeat for task apps; defaults to Code and Terminal. Names match ignoring case.')
    parser.add_argument('--distracting-app', action='append', default=[],
                        help='Repeat for distracting apps; takes priority over work apps.')
    parser.add_argument('--reading-mode', action='store_true',
                        help='Allow quiet reading in selected work apps without keyboard/mouse activity')
    args = parser.parse_args()

    print(f"Initializing sensors in {args.mode.upper()} mode...")
    vision = DemoVisionPipeline(mode=args.mode, perclos_window_sec=PERCLOS_WINDOW_SEC)
    desktop = DesktopPipeline()
    companion = TamagotchiSerial(args.port, BAUD_RATE)
    cap = cv2.VideoCapture(0)

    csv_filename = f'telemetry_{args.mode}.csv'
    csv_file = open(csv_filename, mode='w', newline='')
    writer = csv.writer(csv_file)
    writer.writerow(["Timestamp", "CPU_Percent", "RAM_Percent", "Loop_Time_ms", "Context_Updated",
                     "Focus_Score", "Focus_Target", "Focus_Reason"])

    psutil.cpu_percent(interval=None)

    last_poll_time = time.monotonic()
    last_log_time = time.monotonic()
    last_send_time = last_poll_time
    scorer = FocusScorer(work_apps=args.work_apps if args.work_apps is not None else DEFAULT_WORK_APPS,
                         distracting_apps=args.distracting_app, reading_mode=args.reading_mode)
    smoothed_score = scorer.score
    current_state = STATE_FOCUSED

    print(f"Live scoring started. Desktop context every {POLL_INTERVAL_SEC}s; hardware updates every {OUTPUT_INTERVAL_SEC}s. Logs: {csv_filename}.")
    print(f"Work apps: {sorted(scorer.work_apps)} | Reading mode: {scorer.reading_mode}")
    print("Demo Hotkeys: [1] Highly Focused | [2] Focused | [3] Distracted | [4] Highly Distracted | [r] Reading mode | [q] Quit\n")

    while cap.isOpened():
        loop_start = time.monotonic()
        context_updated = False

        ret, frame = cap.read()
        if not ret:
            print("ERROR: Could not read from the webcam! Check your Camera permissions in System Settings.")
            break

        # Sensor events are informational; hover never modifies the focus score.
        companion.poll_incoming_events()

        # Process vision every frame so PERCLOS rolling history is accurate
        face_metrics = vision.process_frame(frame)

        current_time = time.monotonic()
        time_left = POLL_INTERVAL_SEC - (current_time - last_poll_time)

        if time_left <= 0:
            context_updated = True
            desktop_metrics = desktop.get_current_metrics()
            scorer.set_desktop_context(desktop_metrics, time.monotonic())
            last_poll_time = time.monotonic()
            time_left = POLL_INTERVAL_SEC

        now = time.monotonic()
        smoothed_score = scorer.observe(face_metrics, now)
        # Match the integer score shown on the device to the state thresholds.
        displayed_score = int(round(smoothed_score))
        current_state = classify_with_hysteresis(displayed_score, current_state)
        if now - last_send_time >= OUTPUT_INTERVAL_SEC:
            companion.send_packet(current_state, displayed_score)
            last_send_time = now
        if now - last_log_time >= LOG_INTERVAL_SEC:
            print(f"Focus: {displayed_score} | Target: {scorer.target:.1f} | "
                  f"{scorer.reason} | State: {STATE_NAMES[current_state]}")

        # Update UI overlay on video feed
        cv2.putText(frame, f"Mode: {args.mode.upper()} | Reading: {'ON' if scorer.reading_mode else 'OFF'} | 'q' to quit",
                    (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
        cv2.putText(frame, "[1-4] Demo states | [r] Reading mode",
                    (20, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        if smoothed_score is not None:
            if smoothed_score >= 60:
                color = (0, 255, 0)      # Green (Focused / Highly Focused)
            elif smoothed_score >= 30:
                color = (0, 255, 255)    # Yellow (Distracted)
            else:
                color = (0, 0, 255)      # Red (Highly Distracted)

            cv2.putText(frame, f"Focus: {displayed_score}/100 | {STATE_NAMES[current_state]}",
                        (20, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)

        cv2.imshow("Group 31 - Live Focus Inference", frame)

        # Demo Hotkeys for instant verification
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('r'):
            scorer.set_reading_mode(not scorer.reading_mode)
            print(f'Reading mode: {scorer.reading_mode}')
        elif key in (ord('1'), ord('2'), ord('3'), ord('4')):
            preset_scores = {ord('1'): 92.0, ord('2'): 72.0, ord('3'): 45.0, ord('4'): 15.0}
            smoothed_score = preset_scores[key]
            scorer.override(smoothed_score, time.monotonic())
            current_state = classify_with_hysteresis(smoothed_score, current_state)
            print(f"\n[DEMO OVERRIDE] State: {STATE_NAMES[current_state]} | Score: {smoothed_score:.0f}")
            companion.send_packet(current_state, smoothed_score)

        current_time = time.monotonic()

        # Log telemetry every second, including the current score explanation
        if current_time - last_log_time >= LOG_INTERVAL_SEC:
            loop_time_ms = (current_time - loop_start) * 1000
            cpu_usage = psutil.cpu_percent(interval=None)
            ram_usage = psutil.virtual_memory().percent

            writer.writerow([time.time(), cpu_usage, ram_usage, loop_time_ms, context_updated,
                             round(scorer.score, 2), round(scorer.target, 2), scorer.reason])
            last_log_time = current_time

    # Cleanup
    csv_file.close()
    companion.close()
    desktop.close()

    vision.close()

    cap.release()
    cv2.destroyAllWindows()
    print("Inference stopped.")


if __name__ == "__main__":
    main()
