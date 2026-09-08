
import sys
import os
import re
import time
import threading
from datetime import datetime, timezone
 
import cv2
import serial
import serial.tools.list_ports
import pandas as pd
 
from PySide6.QtCore import Qt, QThread, Signal, QTimer
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QApplication, QWidget, QLabel, QPushButton, QLineEdit, QFileDialog,
    QVBoxLayout, QHBoxLayout, QGroupBox, QFormLayout, QComboBox, QSpinBox,
    QMessageBox, QFrame, QPlainTextEdit
)


class ExperimentClock:
    """Shared monotonic elapsed clock with a wall-clock timestamp anchor."""

    def __init__(self):
        self.start_time = None
        self.unix_start_time = None
        self.start_gate = threading.Event()

    def start(self):
        self.start_time = time.perf_counter()
        self.unix_start_time = time.time()
        self.start_gate.set()

    def wait(self):
        self.start_gate.wait()

    def elapsed(self):
        return time.perf_counter() - self.start_time if self.start_time else None

    def unix_timestamp(self):
        if self.start_time is None or self.unix_start_time is None:
            return time.time()
        return self.unix_start_time + self.elapsed()
 
 
# --------------------------------------------------------------------------- #
# Video recording thread
# --------------------------------------------------------------------------- #
class VideoThread(QThread):
    frame_ready = Signal(QImage)
    error = Signal(str)
    device_ready = Signal(str)
 
    def __init__(self, camera_index: int, output_path: str, fps: int = 30,
                 frame_size: tuple = (640, 480), clock=None):
        super().__init__()
        self.camera_index = camera_index
        self.output_path = output_path
        self.fps = fps
        self.frame_size = frame_size
        self.clock = clock or ExperimentClock()
        self._running = False
        self.frames_written = 0
        self.start_time = None
        self.motion_samples = []
        self.frame_timestamps = []
        self.read_failures = 0
        self.camera_status = "not_started"
        self._previous_face = None
        self._face_baseline = None
        self._face_cascade = None
        self.sync_overlay_pending = False
 
    def run(self):
        cap = cv2.VideoCapture(self.camera_index)
        if not cap.isOpened():
            self.camera_status = "failed"
            self.error.emit(f"Could not open camera index {self.camera_index}")
            return
 
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.frame_size[0])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.frame_size[1])
 
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(self.output_path, fourcc, self.fps, self.frame_size)
        if not writer.isOpened():
            self.camera_status = "failed"
            self.error.emit("Could not open video writer (check output path/codec)")
            cap.release()
            return
 
        self.device_ready.emit("camera")
        self.camera_status = "ready"
        self._running = True
        self.clock.wait()
        self.start_time = self.clock.start_time
        self.sync_overlay_pending = True
        interval = 1.0 / self.fps
 
        while self._running:
            loop_start = time.time()
            ok, frame = cap.read()
            if not ok:
                self.read_failures += 1
                continue
 
            # Resize to the fixed output size if camera didn't honor the request
            if (frame.shape[1], frame.shape[0]) != self.frame_size:
                frame = cv2.resize(frame, self.frame_size)

            if self.sync_overlay_pending:
                cv2.putText(
                    frame, "SYNC_MARKER", (40, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3,
                )
                self.sync_overlay_pending = False
 
            writer.write(frame)
            self.frames_written += 1
            experiment_time = time.perf_counter() - self.start_time
            frame_time = self.clock.unix_start_time + experiment_time
            self.frame_timestamps.append({
                "frame_number": self.frames_written,
                "unix_timestamp": frame_time,
                "experiment_time_seconds": experiment_time,
            })

            # Save a simple face-region motion proxy for later review. This is
            # not a diagnostic microexpression or stress classifier.
            motion = None
            self.motion_samples.append((time.time(), motion))
 
            # Convert BGR (OpenCV) -> RGB QImage for live preview
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            h, w, ch = rgb.shape
            qimg = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888).copy()
            self.frame_ready.emit(qimg)
 
            # Try to hold roughly steady fps
            elapsed = time.time() - loop_start
            sleep_time = interval - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)
 
        cap.release()
        writer.release()
        if self.camera_status == "ready":
            self.camera_status = "stopped"
 
    def stop(self):
        self._running = False
        self.clock.start_gate.set()
        self.wait()

    def get_motion_dataframe(self) -> pd.DataFrame:
        rows = []
        for timestamp, motion in self.motion_samples:
            change = (motion - self._face_baseline) / self._face_baseline * 100.0 \
                if motion is not None and self._face_baseline else None
            rows.append((timestamp, motion, change))
        return pd.DataFrame(rows, columns=[
            "unix_timestamp", "face_motion_proxy", "face_motion_change_percent",
        ])

    def get_frame_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(self.frame_timestamps)
 
 
# --------------------------------------------------------------------------- #
# GSR (serial) acquisition thread
# --------------------------------------------------------------------------- #
class GSRThread(QThread):
    error = Signal(str)
    latest_value = Signal(float)
    baseline_ready = Signal(float)
    collection_complete = Signal()
    device_ready = Signal(str)
 
    def __init__(self, port: str, baud: int = 9600, baseline_seconds: int = 60,
                 test_seconds: int = 240, clock=None):
        super().__init__()
        self.port = port
        self.baud = baud
        self.baseline_seconds = baseline_seconds
        self._running = False
        self.test_seconds = test_seconds
        self.clock = clock or ExperimentClock()
        self.raw_samples = []
        self.start_time = None
        self.unix_start_time = None
        self.invalid_samples = 0
        self.empty_reads = 0
        self.gsr_status = "not_started"
        self.error_message = ""
 
    def run(self):
        try:
            ser = serial.Serial(self.port, self.baud, timeout=1)
        except Exception as e:
            self.gsr_status = "failed"
            self.error_message = str(e)
            self.error.emit(f"Could not open serial port {self.port}: {e}")
            return
 
        # Let the connection settle (Arduino resets on serial open)
        time.sleep(2)
        ser.reset_input_buffer()
        self.device_ready.emit("gsr")
        self.gsr_status = "ready"
 
        self._running = True
        self.clock.wait()
        self.start_time = self.clock.start_time
        self.unix_start_time = self.clock.unix_start_time
 
        while self._running:
            try:
                raw_bytes = ser.readline()
                if not raw_bytes:
                    self.empty_reads += 1
                    continue
                raw = raw_bytes.decode("utf-8", errors="ignore").strip()
                if not raw:
                    self.invalid_samples += 1
                    continue

                elapsed = time.perf_counter() - self.start_time
                now = self.unix_start_time + elapsed
                raw_sample = {
                    "sample_number": len(self.raw_samples) + 1,
                    "unix_timestamp": now,
                    "experiment_time_seconds": elapsed,
                    "raw_serial": raw,
                    "parsed_value": None,
                    "parse_status": "invalid",
                }
 
                # Accept plain values and labeled output such as "GSR: 512"
                # or "A0: 512" without mistaking the label's zero for data.
                value_text = re.split(r"[:=]", raw, maxsplit=1)[-1]
                match = re.search(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)", value_text)
                if not match:
                    raise ValueError("no numeric GSR value")
                value = float(match.group())
                raw_sample["parsed_value"] = value
                raw_sample["parse_status"] = "valid"
                self.raw_samples.append(raw_sample)
 
                self.latest_value.emit(value)
 
            except ValueError:
                self.invalid_samples += 1
                self.raw_samples.append(raw_sample)
                # Non-numeric line (e.g. a startup banner) - skip it
                continue
            except Exception as e:
                self.gsr_status = "failed"
                self.error_message = str(e)
                self.error.emit(f"Serial read error: {e}")
                break
 
        ser.close()
        if self.gsr_status == "ready":
            self.gsr_status = "stopped"
 
    def stop(self):
        self._running = False
        self.clock.start_gate.set()
        self.wait()
 
    def get_raw_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(self.raw_samples, columns=[
            "sample_number", "unix_timestamp", "experiment_time_seconds",
            "raw_serial", "parsed_value", "parse_status",
        ])
 
 
# --------------------------------------------------------------------------- #
# Main window
# --------------------------------------------------------------------------- #
class MainWindow(QWidget):
    BASELINE_SECONDS = 120
    INSTRUCTION_SECONDS = 30
    TASK_SECONDS = 300
    POST_TASK_SECONDS = 30

    def __init__(self):
        super().__init__()
        self.setWindowTitle("GSR + Video Recorder")
        self.resize(820, 760)
 
        self.video_thread = None
        self.gsr_thread = None
        self.output_folder = ""
        self.session_folder = ""
        self.recording = False
        self.clock = None
        self.ready_devices = set()
        self.events = []
        self.protocol_timer = QTimer(self)
        self.protocol_timer.setInterval(100)
        self.protocol_timer.timeout.connect(self._advance_protocol)
        self.protocol_schedule = []
        self.next_event_index = 0
        self.protocol_start_perf = None
        self.question_records = []
        self.session_status = "not_started"
        self.camera_error = False
        self.gsr_error = False
 
        self._build_ui()
        self._refresh_serial_ports()
 
    # ---------------------------- UI ---------------------------- #
    def _build_ui(self):
        layout = QVBoxLayout(self)
 
        # --- Session settings ---
        session_box = QGroupBox("Session")
        form = QFormLayout()
 
        self.name_input = QLineEdit()
        self.name_input.setPlaceholderText("e.g. participant_01")
        form.addRow("Participant / session name:", self.name_input)
 
        folder_row = QHBoxLayout()
        self.folder_label = QLabel("(no folder selected)")
        self.folder_label.setStyleSheet("color: #666;")
        choose_folder_btn = QPushButton("Choose folder...")
        choose_folder_btn.clicked.connect(self._choose_folder)
        folder_row.addWidget(self.folder_label, 1)
        folder_row.addWidget(choose_folder_btn)
        form.addRow("Save location:", folder_row)
 
        session_box.setLayout(form)
        layout.addWidget(session_box)
 
        # --- Device settings ---
        device_box = QGroupBox("Devices")
        dform = QFormLayout()
 
        self.camera_index_spin = QSpinBox()
        self.camera_index_spin.setRange(0, 10)
        dform.addRow("Camera index:", self.camera_index_spin)
 
        self.fps_spin = QSpinBox()
        self.fps_spin.setRange(1, 60)
        self.fps_spin.setValue(30)
        dform.addRow("Video FPS:", self.fps_spin)

        self.baseline_spin = QSpinBox()
        self.baseline_spin.setRange(self.BASELINE_SECONDS, self.BASELINE_SECONDS)
        self.baseline_spin.setValue(self.BASELINE_SECONDS)
        self.baseline_spin.setEnabled(False)
        dform.addRow("Baseline seconds:", self.baseline_spin)
 
        port_row = QHBoxLayout()
        self.port_combo = QComboBox()
        self.port_combo.setEditable(True)
        refresh_btn = QPushButton("Refresh")
        refresh_btn.clicked.connect(self._refresh_serial_ports)
        port_row.addWidget(self.port_combo, 1)
        port_row.addWidget(refresh_btn)
        dform.addRow("GSR serial port:", port_row)
 
        self.baud_combo = QComboBox()
        self.baud_combo.addItems(["9600", "19200", "38400", "57600", "115200"])
        self.baud_combo.setCurrentText("115200")
        dform.addRow("Baud rate:", self.baud_combo)
 
        device_box.setLayout(dform)
        layout.addWidget(device_box)

        question_box = QGroupBox("Academic task questions")
        question_layout = QVBoxLayout()
        self.question_edit = QPlainTextEdit()
        self.question_edit.setPlaceholderText(
            "Enter 2 or 3 standardized questions, one question per line."
        )
        self.question_edit.setPlainText(
            "Question 1: Enter the first standardized reasoning question.\n"
            "Question 2: Enter the second standardized reasoning question.\n"
            "Question 3: Enter the third standardized reasoning question."
        )
        self.question_edit.setMaximumHeight(90)
        question_layout.addWidget(self.question_edit)
        question_box.setLayout(question_layout)
        layout.addWidget(question_box)
 
        # --- Preview ---
        self.preview_label = QLabel("Camera preview will appear here")
        self.preview_label.setAlignment(Qt.AlignCenter)
        self.preview_label.setFixedHeight(280)
        self.preview_label.setFrameShape(QFrame.Box)
        self.preview_label.setStyleSheet("background:#111; color:#aaa;")
        layout.addWidget(self.preview_label)

        self.question_display = QLabel("Experiment instructions will appear here")
        self.question_display.setWordWrap(True)
        self.question_display.setMinimumHeight(55)
        self.question_display.setFrameShape(QFrame.Box)
        layout.addWidget(self.question_display)
 
        # --- Live status ---
        status_row = QHBoxLayout()
        self.status_label = QLabel("Idle")
        self.phase_label = QLabel("Phase: NOT STARTED")
        self.countdown_label = QLabel("Time: --")
        self.gsr_value_label = QLabel("GSR: --")
        status_row.addWidget(self.phase_label)
        status_row.addWidget(self.status_label)
        status_row.addWidget(self.countdown_label)
        status_row.addStretch()
        status_row.addWidget(self.gsr_value_label)
        layout.addLayout(status_row)
 
        # --- Controls ---
        btn_row = QHBoxLayout()
        self.start_btn = QPushButton("Start Experiment")
        self.start_btn.setStyleSheet("background:#2e7d32; color:white; padding:8px;")
        self.start_btn.clicked.connect(self.start_recording)
 
        self.stop_btn = QPushButton("Stop Experiment")
        self.stop_btn.setStyleSheet("background:#c62828; color:white; padding:8px;")
        self.stop_btn.clicked.connect(self.stop_recording)
        self.stop_btn.setEnabled(False)
 
        btn_row.addWidget(self.start_btn)
        btn_row.addWidget(self.stop_btn)
        layout.addLayout(btn_row)
 
    def _refresh_serial_ports(self):
        self.port_combo.clear()
        ports = [p.device for p in serial.tools.list_ports.comports()]
        preferred = [p for p in ports if p.startswith("/dev/ttyUSB") or p.startswith("/dev/ttyACM")]
        ports = preferred + [p for p in ports if p not in preferred]
        if ports:
            self.port_combo.addItems(ports)
        else:
            self.port_combo.addItem("No ports found")
 
    def _choose_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "Choose save folder")
        if folder:
            self.output_folder = folder
            self.folder_label.setText(folder)
            self.folder_label.setStyleSheet("color: #000;")

    def _next_participant_id(self):
        existing = []
        for entry in os.listdir(self.output_folder):
            match = re.fullmatch(r"P(\d+)(?:_\d{8}_\d{6})?", entry)
            if match:
                existing.append(int(match.group(1)))
        return f"P{max(existing, default=0) + 1:03d}"

    def _log_event(self, event_name, details="", elapsed=None):
        if self.clock and self.clock.start_time:
            elapsed = self.clock.elapsed() if elapsed is None else elapsed
            timestamp = self.clock.unix_start_time + elapsed
        else:
            elapsed = None if elapsed is None else elapsed
            timestamp = time.time()
        self.events.append({
            "event_name": event_name,
            "unix_timestamp": timestamp,
            "experiment_time_seconds": elapsed,
            "details": details,
        })

    def _on_device_ready(self, device):
        self.ready_devices.add(device)
        self.status_label.setText(f"{device.upper()} ready; waiting for other device")
        if (self.ready_devices == {"camera", "gsr"}
                and self.protocol_start_perf is None):
            self._start_experiment_clock()

    def _parse_questions(self):
        questions = [line.strip() for line in self.question_edit.toPlainText().splitlines()
                     if line.strip()]
        return questions[:3]

    def _start_experiment_clock(self):
        self.clock.start()
        self.protocol_start_perf = self.clock.start_time
        self.question_records = []
        questions = self._parse_questions()
        if len(questions) < 2:
            self._on_thread_error("Please configure at least two task questions.")
            return

        question_duration = self.TASK_SECONDS / len(questions)
        schedule = [
            (0.0, "SESSION_START", "master clock started"),
            (0.0, "SYNC_MARKER", "visual marker on first video frame"),
            (0.0, "BASELINE_START", "quiet baseline"),
            (self.BASELINE_SECONDS, "BASELINE_END", ""),
            (self.BASELINE_SECONDS, "INSTRUCTION_START", ""),
            (self.BASELINE_SECONDS + self.INSTRUCTION_SECONDS,
             "INSTRUCTION_END", ""),
            (self.BASELINE_SECONDS + self.INSTRUCTION_SECONDS,
             "TASK_START", "timed academic task"),
        ]
        task_start = self.BASELINE_SECONDS + self.INSTRUCTION_SECONDS
        for index, question in enumerate(questions, start=1):
            question_start = task_start + (index - 1) * question_duration
            question_end = task_start + index * question_duration
            self.question_records.append({
                "question_index": index,
                "question_text": question,
                "start_seconds": question_start,
                "end_seconds": question_end,
            })
            schedule.append((question_start, f"QUESTION_{index}_START", question))
            schedule.append((question_end, f"QUESTION_{index}_END", question))
        task_end = task_start + self.TASK_SECONDS
        schedule.extend([
            (task_end, "TASK_END", ""),
            (task_end, "POST_TASK_START", ""),
            (task_end + self.POST_TASK_SECONDS, "POST_TASK_END", ""),
            (task_end + self.POST_TASK_SECONDS, "SESSION_END", ""),
        ])
        self.protocol_schedule = sorted(schedule, key=lambda item: item[0])
        self.next_event_index = 0
        self.session_status = "recording"
        self.protocol_timer.start()
        self._advance_protocol()

    def _advance_protocol(self):
        if not self.recording or not self.clock or not self.clock.start_time:
            return
        elapsed = self.clock.elapsed()
        while (self.next_event_index < len(self.protocol_schedule)
               and elapsed >= self.protocol_schedule[self.next_event_index][0]):
            event_time, event_name, details = self.protocol_schedule[self.next_event_index]
            self._log_event(event_name, details, event_time)
            if event_name == "SESSION_END":
                self._finish_session("complete")
                return
            self.next_event_index += 1

        if elapsed < self.BASELINE_SECONDS:
            phase = "BASELINE"
            remaining = self.BASELINE_SECONDS - elapsed
        elif elapsed < self.BASELINE_SECONDS + self.INSTRUCTION_SECONDS:
            phase = "INSTRUCTIONS"
            remaining = self.BASELINE_SECONDS + self.INSTRUCTION_SECONDS - elapsed
        elif elapsed < self.BASELINE_SECONDS + self.INSTRUCTION_SECONDS + self.TASK_SECONDS:
            phase = "TIMED TASK"
            task_elapsed = elapsed - self.BASELINE_SECONDS - self.INSTRUCTION_SECONDS
            remaining = self.TASK_SECONDS - task_elapsed
        else:
            phase = "POST-TASK"
            remaining = self.BASELINE_SECONDS + self.INSTRUCTION_SECONDS + self.TASK_SECONDS + self.POST_TASK_SECONDS - elapsed
        self.phase_label.setText(f"Phase: {phase}")
        self.countdown_label.setText(f"Time remaining: {max(0, remaining):05.1f}s")
        self.status_label.setText(
            "Recording" if phase != "INSTRUCTIONS" else "Instructions"
        )
        if phase == "TIMED TASK":
            task_elapsed = elapsed - self.BASELINE_SECONDS - self.INSTRUCTION_SECONDS
            question_index = min(
                len(self.question_records) - 1,
                int(task_elapsed / (self.TASK_SECONDS / len(self.question_records))),
            )
            self.status_label.setText(
                f"Question {question_index + 1} of {len(self.question_records)}"
            )
            self.question_display.setText(
                self.question_records[question_index]["question_text"]
            )
        elif phase == "INSTRUCTIONS":
            self.question_display.setText(
                "You will answer difficult academic questions under time pressure."
            )
        elif phase == "BASELINE":
            self.question_display.setText("Please sit quietly and relax.")
        else:
            self.question_display.setText("The task is complete. Please remain still.")
        if self.gsr_error or self.camera_error:
            failed_devices = []
            if self.gsr_error:
                failed_devices.append("GSR")
            if self.camera_error:
                failed_devices.append("camera")
            self.status_label.setText(
                f"Recording; unavailable: {', '.join(failed_devices)}"
            )
 
    # ------------------------- Recording ------------------------- #
    def start_recording(self):
        if not self.output_folder:
            QMessageBox.warning(self, "Missing folder", "Please choose a folder to save the files.")
            return

        questions = self._parse_questions()
        if len(questions) not in (2, 3):
            QMessageBox.warning(self, "Questions required", "Enter exactly 2 or 3 questions.")
            return
 
        port = self.port_combo.currentText().strip()
        if not port or port == "No ports found":
            QMessageBox.warning(self, "No GSR device", "Connect the GSR device before starting.")
            return

        participant_id = self.name_input.text().strip() or self._next_participant_id()
        safe_name = "".join(c for c in participant_id if c.isalnum() or c in ("_", "-"))
        if not safe_name:
            safe_name = self._next_participant_id()
        self.participant_id = safe_name
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.session_folder = os.path.join(self.output_folder, f"{safe_name}_{timestamp}")
        os.makedirs(self.session_folder, exist_ok=False)
        base = safe_name
 
        self.video_path = os.path.join(self.session_folder, "video.mp4")
        self.raw_gsr_path = os.path.join(self.session_folder, "raw_gsr.csv")
        self.video_frames_path = os.path.join(self.session_folder, "video_frames.csv")
        self.events_path = os.path.join(self.session_folder, "events.csv")
        self.qc_path = os.path.join(self.session_folder, "session_qc.csv")
        self.questionnaire_path = os.path.join(self.session_folder, "questionnaire.csv")
 
        baud = int(self.baud_combo.currentText())
 
        self.clock = ExperimentClock()
        self.protocol_start_perf = None
        self.ready_devices = set()
        self.events = []
        self.protocol_schedule = []
        self.next_event_index = 0
        self.camera_error = False
        self.gsr_error = False
        self.session_status = "preparing"
        self.recording = True
        self._start_video_thread()

        # Calibrate GSR before starting the test recording.
        self.gsr_thread = GSRThread(
            port=port,
            baud=baud,
            baseline_seconds=self.baseline_spin.value(),
            clock=self.clock,
        )
        self.gsr_thread.device_ready.connect(self._on_device_ready)
        self.gsr_thread.error.connect(self._on_thread_error)
        self.gsr_thread.latest_value.connect(self._update_gsr_label)
        self.gsr_thread.start()
 
        self.start_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.status_label.setText(
            "Preparing devices..."
        )

    def _start_video_thread(self):
        self.video_thread = VideoThread(
            camera_index=self.camera_index_spin.value(),
            output_path=self.video_path,
            fps=self.fps_spin.value(),
            clock=self.clock,
        )
        self.video_thread.device_ready.connect(self._on_device_ready)
        self.video_thread.frame_ready.connect(self._update_preview)
        self.video_thread.error.connect(self._on_thread_error)
        self.video_thread.start()

    def _on_collection_complete(self):
        return
 
    def stop_recording(self):
        if not self.recording:
            return

        self._finish_session("stopped_early")

    def _finish_session(self, session_status):
        if not self.recording:
            return

        if session_status == "complete" and (self.gsr_error or self.camera_error):
            session_status = "complete_with_device_error"

        self.protocol_timer.stop()
        elapsed = self.clock.elapsed() if self.clock and self.clock.start_time else 0.0
        if not any(event["event_name"] == "SESSION_END" for event in self.events):
            self._log_event("SESSION_END", session_status, elapsed)
        self.session_status = session_status
        self.status_label.setText("Saving session data...")
        QApplication.processEvents()
 
        video_thread = self.video_thread
        gsr_thread = self.gsr_thread
        if video_thread:
            video_thread.stop()
        if gsr_thread:
            gsr_thread.stop()

        raw_df = gsr_thread.get_raw_dataframe() if gsr_thread else pd.DataFrame()
        raw_records = raw_df.to_dict("records")
        for record in raw_records:
            record["participant_id"] = self.participant_id
            record["session_id"] = os.path.basename(self.session_folder)
            record["sample_index"] = record.pop("sample_number", None)
            record["gsr_raw"] = record.get("parsed_value")
            record["timestamp_utc"] = datetime.fromtimestamp(
                record["unix_timestamp"], timezone.utc
            ).isoformat()
        pd.DataFrame(raw_records, columns=[
            "participant_id", "session_id", "sample_index", "unix_timestamp",
            "timestamp_utc", "experiment_time_seconds", "gsr_raw",
            "raw_serial", "parsed_value", "parse_status",
        ]).to_csv(self.raw_gsr_path, index=False, float_format="%.10g")

        frame_df = (video_thread.get_frame_dataframe()
                    if video_thread else pd.DataFrame())
        frame_records = frame_df.to_dict("records")
        for record in frame_records:
            record["participant_id"] = self.participant_id
            record["session_id"] = os.path.basename(self.session_folder)
            record["frame_index"] = record.pop("frame_number", None)
            record["timestamp_utc"] = datetime.fromtimestamp(
                record["unix_timestamp"], timezone.utc
            ).isoformat()
        pd.DataFrame(frame_records, columns=[
            "participant_id", "session_id", "frame_index", "unix_timestamp",
            "timestamp_utc", "experiment_time_seconds",
        ]).to_csv(self.video_frames_path, index=False, float_format="%.10g")

        pd.DataFrame(self.events, columns=[
            "event_name", "unix_timestamp", "experiment_time_seconds", "details",
        ]).to_csv(self.events_path, index=False, float_format="%.10g")

        for question in self.question_records:
            question["participant_id"] = self.participant_id
            question["session_id"] = os.path.basename(self.session_folder)
        pd.DataFrame(self.question_records, columns=[
            "participant_id", "session_id", "question_index", "question_text",
            "start_seconds", "end_seconds",
        ]).to_csv(self.questionnaire_path, index=False)

        gsr_count = len(raw_df)
        valid_count = int((raw_df["parse_status"] == "valid").sum()) \
            if not raw_df.empty else 0
        invalid_count = gsr_count - valid_count
        if len(raw_df) > 1:
            gsr_duration = (raw_df["experiment_time_seconds"].max()
                            - raw_df["experiment_time_seconds"].min())
        else:
            gsr_duration = 0.0
        gsr_rate = valid_count / gsr_duration if gsr_duration > 0 else 0.0
        video_count = video_thread.frames_written if video_thread else 0
        if len(frame_df) > 1:
            video_duration = (frame_df["experiment_time_seconds"].max()
                              - frame_df["experiment_time_seconds"].min())
        else:
            video_duration = 0.0
        actual_fps = ((video_count - 1) / video_duration
                      if video_duration > 0 else 0.0)
        expected_total = self.BASELINE_SECONDS + self.INSTRUCTION_SECONDS \
            + self.TASK_SECONDS + self.POST_TASK_SECONDS
        camera_status = video_thread.camera_status if video_thread else "not_started"
        gsr_status = gsr_thread.gsr_status if gsr_thread else "not_started"
        qc = pd.DataFrame([{
            "participant_id": self.participant_id,
            "session_id": os.path.basename(self.session_folder),
            "total_duration": elapsed,
            "baseline_duration": min(elapsed, self.BASELINE_SECONDS),
            "task_duration": max(0.0, min(elapsed - self.BASELINE_SECONDS
                                             - self.INSTRUCTION_SECONDS,
                                             self.TASK_SECONDS)),
            "gsr_sample_count": gsr_count,
            "estimated_gsr_sampling_rate": gsr_rate,
            "video_frame_count": video_count,
            "actual_video_fps": actual_fps,
            "video_duration": video_duration,
            "invalid_gsr_samples": invalid_count,
            "missing_gsr_samples_if_detectable": gsr_thread.empty_reads if gsr_thread else "unknown",
            "camera_status": camera_status,
            "camera_read_failures": video_thread.read_failures if video_thread else "unknown",
            "gsr_status": gsr_status,
            "synchronization_status": "master_clock_started" if self.protocol_start_perf else "not_started",
            "session_status": session_status,
            "expected_total_duration": expected_total,
        }])
        qc.to_csv(self.qc_path, index=False, float_format="%.10g")
 
        self.recording = False
        self.video_thread = None
        self.gsr_thread = None
        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
 
        self.phase_label.setText("Phase: SESSION COMPLETE")
        self.countdown_label.setText(f"Total time: {elapsed:.1f}s")
        self.status_label.setText("Session complete")
        QMessageBox.information(
            self, "Session complete",
            f"Session status: {session_status}\n"
            f"GSR samples: {gsr_count}\n"
            f"Video frames: {video_count}\n"
            f"Estimated GSR rate: {gsr_rate:.2f} Hz\n"
            f"Actual video FPS: {actual_fps:.2f}"
        )
 
    # ------------------------- Slots ------------------------- #
    def _update_preview(self, qimg: QImage):
        pixmap = QPixmap.fromImage(qimg).scaled(
            self.preview_label.width(), self.preview_label.height(),
            Qt.KeepAspectRatio, Qt.SmoothTransformation
        )
        self.preview_label.setPixmap(pixmap)
 
    def _update_gsr_label(self, value: float):
        self.gsr_value_label.setText(f"GSR raw: {value:.2f}")
 
    def _on_thread_error(self, message: str):
        error_text = message.lower()
        if "camera" in error_text or "video" in error_text:
            self.camera_error = True
            device = "camera"
        else:
            self.gsr_error = True
            device = "gsr"
        if self.recording:
            self._log_event(f"{device.upper()}_ERROR", "acquisition failure")
            self.status_label.setText(f"{device.upper()} unavailable; saving collected data")
        # Before the master clock starts, both devices are required for a valid
        # synchronized session. After it starts, preserve the healthy modality.
        if self.recording and not self.clock.start_time:
            self._finish_session("device_error_before_start")
 
    def closeEvent(self, event):
        if self.recording:
            self.stop_recording()
        event.accept()
 
 
def main():
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())
 
 
if __name__ == "__main__":
    main()
