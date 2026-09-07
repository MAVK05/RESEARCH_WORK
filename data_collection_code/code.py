
import sys
import os
import re
import statistics
import time
import threading
from datetime import datetime
 
import cv2
import serial
import serial.tools.list_ports
import pandas as pd
 
from PySide6.QtCore import Qt, QThread, Signal, QTimer
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QApplication, QWidget, QLabel, QPushButton, QLineEdit, QFileDialog,
    QVBoxLayout, QHBoxLayout, QGroupBox, QFormLayout, QComboBox, QSpinBox,
    QMessageBox, QFrame
)


class ExperimentClock:
    """Shared wall-clock anchor for all acquisition threads."""

    def __init__(self):
        self.start_time = None
        self.start_gate = threading.Event()

    def start(self):
        self.start_time = time.time()
        self.start_gate.set()

    def wait(self):
        self.start_gate.wait()
 
 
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
        self._previous_face = None
        self._face_baseline = None
        self._face_cascade = None
 
    def run(self):
        cap = cv2.VideoCapture(self.camera_index)
        if not cap.isOpened():
            self.error.emit(f"Could not open camera index {self.camera_index}")
            return
 
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.frame_size[0])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.frame_size[1])
 
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(self.output_path, fourcc, self.fps, self.frame_size)
        if not writer.isOpened():
            self.error.emit("Could not open video writer (check output path/codec)")
            cap.release()
            return
 
        self.device_ready.emit("camera")
        self._running = True
        self.clock.wait()
        self.start_time = self.clock.start_time
        interval = 1.0 / self.fps
 
        while self._running:
            loop_start = time.time()
            ok, frame = cap.read()
            if not ok:
                continue
 
            # Resize to the fixed output size if camera didn't honor the request
            if (frame.shape[1], frame.shape[0]) != self.frame_size:
                frame = cv2.resize(frame, self.frame_size)
 
            writer.write(frame)
            self.frames_written += 1
            frame_time = time.time()
            self.frame_timestamps.append({
                "frame_number": self.frames_written,
                "unix_timestamp": frame_time,
                "experiment_time_seconds": frame_time - self.start_time,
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
        self.baseline_value = None
        self._running = False
        self.test_seconds = test_seconds
        self.clock = clock or ExperimentClock()
        self.data = []
        self.second_values = {}
        self.raw_samples = []
        self.start_time = None
        self._lock = threading.Lock()
 
    def run(self):
        try:
            ser = serial.Serial(self.port, self.baud, timeout=1)
        except Exception as e:
            self.error.emit(f"Could not open serial port {self.port}: {e}")
            return
 
        # Let the connection settle (Arduino resets on serial open)
        time.sleep(2)
        ser.reset_input_buffer()
        self.device_ready.emit("gsr")
 
        self._running = True
        self.clock.wait()
        self.start_time = self.clock.start_time
        baseline_end = self.start_time + self.baseline_seconds
        collection_end = baseline_end + self.test_seconds
 
        while self._running:
            try:
                raw = ser.readline().decode("utf-8", errors="ignore").strip()
                if not raw:
                    continue

                now = time.time()
                elapsed = now - self.start_time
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
 
                elapsed_second = int(elapsed)
                with self._lock:
                    self.second_values.setdefault(elapsed_second, []).append(value)

                if now >= baseline_end and self.baseline_value is None:
                    baseline_values = [
                        sample
                        for second, samples in self.second_values.items()
                        if second < self.baseline_seconds
                        for sample in samples
                    ]
                    if baseline_values:
                        self.baseline_value = statistics.mean(baseline_values)
                        self.baseline_ready.emit(self.baseline_value)
                self.latest_value.emit(value)

                if now >= collection_end:
                    self.collection_complete.emit()
                    break
 
            except ValueError:
                self.raw_samples.append(raw_sample)
                # Non-numeric line (e.g. a startup banner) - skip it
                continue
            except Exception as e:
                self.error.emit(f"Serial read error: {e}")
                break
 
        ser.close()
 
    def stop(self):
        self._running = False
        self.clock.start_gate.set()
        self.wait()
 
    def get_dataframe(self) -> pd.DataFrame:
        with self._lock:
            second_values = dict(self.second_values)

        baseline_values = [
            value
            for second, values in second_values.items()
            if second < self.baseline_seconds
            for value in values
        ]
        baseline_average = statistics.mean(baseline_values) if baseline_values else 0.0
        baseline_std = statistics.pstdev(baseline_values) if len(baseline_values) > 1 else 0.0

        rows = []
        for second in sorted(second_values):
            values = second_values[second]
            average = statistics.mean(values)
            deviation = average - baseline_average
            rows.append((
                second,
                self.start_time + second if self.start_time else None,
                "baseline" if second < self.baseline_seconds else "test",
                average,
                baseline_average,
                baseline_std,
                deviation,
                deviation / baseline_std if baseline_std else 0.0,
            ))

        return pd.DataFrame(rows, columns=[
            "elapsed_second", "unix_timestamp", "phase", "gsr_average",
            "baseline_average", "baseline_std_dev", "deviation_from_baseline",
            "deviation_in_baseline_sd",
        ])

    def get_raw_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(self.raw_samples, columns=[
            "sample_number", "unix_timestamp", "experiment_time_seconds",
            "raw_serial", "parsed_value", "parse_status",
        ])
 
 
# --------------------------------------------------------------------------- #
# Main window
# --------------------------------------------------------------------------- #
class MainWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("GSR + Video Recorder")
        self.resize(760, 620)
 
        self.video_thread = None
        self.gsr_thread = None
        self.output_folder = ""
        self.session_folder = ""
        self.recording = False
        self.clock = None
        self.ready_devices = set()
        self.events = []
 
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
        self.baseline_spin.setRange(60, 60)
        self.baseline_spin.setValue(60)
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
        dform.addRow("Baud rate:", self.baud_combo)
 
        device_box.setLayout(dform)
        layout.addWidget(device_box)
 
        # --- Preview ---
        self.preview_label = QLabel("Camera preview will appear here")
        self.preview_label.setAlignment(Qt.AlignCenter)
        self.preview_label.setFixedHeight(280)
        self.preview_label.setFrameShape(QFrame.Box)
        self.preview_label.setStyleSheet("background:#111; color:#aaa;")
        layout.addWidget(self.preview_label)
 
        # --- Live status ---
        status_row = QHBoxLayout()
        self.status_label = QLabel("Idle")
        self.gsr_value_label = QLabel("GSR: --")
        status_row.addWidget(self.status_label)
        status_row.addStretch()
        status_row.addWidget(self.gsr_value_label)
        layout.addLayout(status_row)
 
        # --- Controls ---
        btn_row = QHBoxLayout()
        self.start_btn = QPushButton("Start Recording")
        self.start_btn.setStyleSheet("background:#2e7d32; color:white; padding:8px;")
        self.start_btn.clicked.connect(self.start_recording)
 
        self.stop_btn = QPushButton("Stop Recording")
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
            match = re.fullmatch(r"participant_(\d+)", entry)
            if match:
                existing.append(int(match.group(1)))
        return f"participant_{max(existing, default=0) + 1:03d}"

    def _log_event(self, event_name, details=""):
        timestamp = time.time()
        start = self.clock.start_time if self.clock and self.clock.start_time else timestamp
        self.events.append({
            "event": event_name,
            "unix_timestamp": timestamp,
            "experiment_time_seconds": timestamp - start,
            "details": details,
        })

    def _on_device_ready(self, device):
        self.ready_devices.add(device)
        self._log_event(f"{device}_ready")
        if self.ready_devices == {"camera", "gsr"}:
            self.clock.start()
            self._log_event("sync_marker", "experiment_start")
            self.status_label.setText("Baseline recording: 60 seconds")
 
    # ------------------------- Recording ------------------------- #
    def start_recording(self):
        if not self.output_folder:
            QMessageBox.warning(self, "Missing folder", "Please choose a folder to save the files.")
            return
 
        participant_id = self.name_input.text().strip() or self._next_participant_id()
        safe_name = "".join(c for c in participant_id if c.isalnum() or c in ("_", "-"))
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.session_folder = os.path.join(self.output_folder, f"{safe_name}_{timestamp}")
        os.makedirs(self.session_folder, exist_ok=False)
        base = safe_name
 
        self.video_path = os.path.join(self.session_folder, base + ".mp4")
        self.csv_path = os.path.join(self.session_folder, "gsr_per_second.csv")
        self.raw_csv_path = os.path.join(self.session_folder, "gsr_raw.csv")
        self.events_csv_path = os.path.join(self.session_folder, "events.csv")
        self.frames_csv_path = os.path.join(self.session_folder, "video_frames.csv")
        self.qc_csv_path = os.path.join(self.session_folder, "session_qc.csv")
 
        port = self.port_combo.currentText().strip()
        if not port or port == "No ports found":
            QMessageBox.warning(self, "No serial port", "Please select a valid GSR serial port.")
            return
        baud = int(self.baud_combo.currentText())
 
        self.clock = ExperimentClock()
        self.ready_devices = set()
        self.events = []
        self._log_event("session_created", participant_id)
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
        self.gsr_thread.baseline_ready.connect(self._on_baseline_ready)
        self.gsr_thread.collection_complete.connect(self._on_collection_complete)
        self.gsr_thread.start()
 
        self.start_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.status_label.setText(
            f"Calibrating baseline for {self.baseline_spin.value()} seconds..."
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

    def _on_baseline_ready(self, baseline: float):
        if not baseline or not self.recording:
            return
        self.status_label.setText(
            f"Test recording... baseline GSR: {baseline:.2f}"
        )

    def _on_collection_complete(self):
        if self.recording:
            self.stop_recording()
 
    def stop_recording(self):
        if not self.recording:
            return
 
        self.status_label.setText("Stopping and saving files...")
        QApplication.processEvents()
 
        if self.video_thread:
            self.video_thread.stop()
        if self.gsr_thread:
            self.gsr_thread.stop()
 
        # Save GSR CSV via pandas
        saved_csv = False
        if self.gsr_thread:
            df = self.gsr_thread.get_dataframe()
            raw_df = self.gsr_thread.get_raw_dataframe()
            df.to_csv(self.csv_path, index=False)
            raw_df.to_csv(self.raw_csv_path, index=False)
            valid_samples = int((raw_df["parse_status"] == "valid").sum())
            invalid_samples = len(raw_df) - valid_samples
            duration = (
                raw_df["experiment_time_seconds"].max()
                if not raw_df.empty else 0.0
            )
            observed_rate = valid_samples / duration if duration > 0 else 0.0
            pd.DataFrame([{
                "raw_samples": len(raw_df),
                "valid_samples": valid_samples,
                "invalid_samples": invalid_samples,
                "observed_gsr_rate_hz": observed_rate,
                "video_frames": self.video_thread.frames_written if self.video_thread else 0,
                "video_fps_setting": self.fps_spin.value(),
                "baseline_seconds": self.baseline_spin.value(),
                "test_seconds": self.gsr_thread.test_seconds,
            }]).to_csv(self.qc_csv_path, index=False)
            saved_csv = True
        if self.video_thread:
            self.video_thread.get_frame_dataframe().to_csv(
                self.frames_csv_path, index=False
            )
        self._log_event("session_stopped")
        pd.DataFrame(self.events, columns=[
            "event", "unix_timestamp", "experiment_time_seconds", "details",
        ]).to_csv(self.events_csv_path, index=False)
        frames = self.video_thread.frames_written if self.video_thread else 0
        rows = len(self.gsr_thread.second_values) if self.gsr_thread else 0
 
        self.recording = False
        self.video_thread = None
        self.gsr_thread = None
        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
 
        self.status_label.setText("Idle")
        QMessageBox.information(
            self, "Recording saved",
            f"Video saved to:\n{self.video_path}\n({frames} frames)\n\n"
            f"GSR data saved to:\n{self.csv_path}\n({rows} seconds)\n\n"
            f"Raw GSR data saved to:\n{self.raw_csv_path}\n"
            f"Events saved to:\n{self.events_csv_path}\n"
            f"QC report saved to:\n{self.qc_csv_path}"
            if saved_csv else "Recording stopped, but GSR data could not be saved."
        )
 
    # ------------------------- Slots ------------------------- #
    def _update_preview(self, qimg: QImage):
        pixmap = QPixmap.fromImage(qimg).scaled(
            self.preview_label.width(), self.preview_label.height(),
            Qt.KeepAspectRatio, Qt.SmoothTransformation
        )
        self.preview_label.setPixmap(pixmap)
 
    def _update_gsr_label(self, value: float):
        baseline = self.gsr_thread.baseline_value if self.gsr_thread else None
        if baseline is not None:
            change = ((value - baseline) / abs(baseline) * 100.0
                      if baseline else 0.0)
            self.gsr_value_label.setText(
                f"GSR: {value:.2f} | baseline delta: {value - baseline:+.2f}"
                f" ({change:+.1f}%)"
            )
        else:
            self.gsr_value_label.setText(f"GSR baseline: collecting ({value:.2f})")
 
    def _on_thread_error(self, message: str):
        QMessageBox.critical(self, "Device error", message)
        # Auto-stop if something failed mid-recording
        if self.recording:
            self.stop_recording()
 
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
