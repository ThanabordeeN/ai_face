import sys
import cv2
import numpy as np
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, 
                             QHBoxLayout, QPushButton, QLabel, QCheckBox, 
                             QSlider, QGroupBox, QMessageBox)
from PyQt5.QtCore import Qt, QTimer, pyqtSignal, QThread
from PyQt5.QtGui import QImage, QPixmap, QFont
from yolo_face_detector import YoloFaceDetector


class VideoThread(QThread):
    change_pixmap_signal = pyqtSignal(np.ndarray)
    
    def __init__(self, detector):
        super().__init__()
        self.detector = detector
        self.run_flag = True
        self.confidence = 0.5
        self.show_handsome_filter = False
        
    def run(self):
        # Open webcam
        cap = cv2.VideoCapture(0)
        
        while self.run_flag:
            ret, frame = cap.read()
            if ret:
                # Detect faces
                faces = self.detector.detect_faces(frame)
                
                # Draw detections
                if len(faces) > 0:
                    frame = self.detector.draw_detections(
                        frame, faces, self.show_handsome_filter)
                
                # Emit the frame
                self.change_pixmap_signal.emit(frame)
        
        cap.release()
    
    def stop(self):
        self.run_flag = False
        self.wait()


class FaceDetectionGUI(QMainWindow):
    def __init__(self):
        super().__init__()
        self.detector = YoloFaceDetector()
        self.init_ui()
        self.init_video()
        
    def init_ui(self):
        """Initialize the user interface"""
        self.setWindowTitle("YOLO Face Detection with PyQt5")
        self.setGeometry(100, 100, 1000, 700)
        
        # Central widget
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        # Main layout
        main_layout = QHBoxLayout()
        central_widget.setLayout(main_layout)
        
        # Left panel - Video display
        left_panel = QVBoxLayout()
        
        # Video label
        self.video_label = QLabel()
        self.video_label.setFixedSize(640, 480)
        self.video_label.setStyleSheet("border: 2px solid black; background-color: black;")
        self.video_label.setAlignment(Qt.AlignCenter)
        left_panel.addWidget(self.video_label)
        
        # Status label
        self.status_label = QLabel("Status: Ready")
        self.status_label.setFont(QFont("Arial", 10))
        left_panel.addWidget(self.status_label)
        
        main_layout.addLayout(left_panel)
        
        # Right panel - Controls
        right_panel = QVBoxLayout()
        
        # Control group
        control_group = QGroupBox("Controls")
        control_layout = QVBoxLayout()
        control_group.setLayout(control_layout)
        
        # Start/Stop button
        self.start_button = QPushButton("Start Camera")
        self.start_button.clicked.connect(self.toggle_camera)
        control_layout.addWidget(self.start_button)
        
        # Confidence slider
        confidence_group = QGroupBox("Confidence Threshold")
        confidence_layout = QVBoxLayout()
        confidence_group.setLayout(confidence_layout)
        
        self.confidence_slider = QSlider(Qt.Horizontal)
        self.confidence_slider.setMinimum(10)
        self.confidence_slider.setMaximum(90)
        self.confidence_slider.setValue(50)
        self.confidence_slider.valueChanged.connect(self.update_confidence)
        
        self.confidence_label = QLabel("50%")
        confidence_layout.addWidget(self.confidence_slider)
        confidence_layout.addWidget(self.confidence_label)
        
        control_layout.addWidget(confidence_group)
        
        # Handsome filter checkbox
        self.handsome_checkbox = QCheckBox("Enable Handsome Filter")
        self.handsome_checkbox.stateChanged.connect(self.toggle_handsome_filter)
        control_layout.addWidget(self.handsome_checkbox)
        
        # Screenshot button
        screenshot_button = QPushButton("Take Screenshot")
        screenshot_button.clicked.connect(self.take_screenshot)
        control_layout.addWidget(screenshot_button)
        
        # Exit button
        exit_button = QPushButton("Exit")
        exit_button.clicked.connect(self.close)
        control_layout.addWidget(exit_button)
        
        right_panel.addWidget(control_group)
        
        # Info group
        info_group = QGroupBox("Information")
        info_layout = QVBoxLayout()
        info_group.setLayout(info_layout)
        
        self.face_count_label = QLabel("Faces detected: 0")
        info_layout.addWidget(self.face_count_label)
        
        self.fps_label = QLabel("FPS: 0")
        info_layout.addWidget(self.fps_label)
        
        right_panel.addWidget(info_group)
        
        # Add stretch to push everything up
        right_panel.addStretch()
        
        main_layout.addLayout(right_panel)
        
    def init_video(self):
        """Initialize video capture"""
        self.thread = VideoThread(self.detector)
        self.thread.change_pixmap_signal.connect(self.update_image)
        self.thread.started.connect(self.video_started)
        self.thread.finished.connect(self.video_stopped)
        
        # Timer for FPS calculation
        self.frame_count = 0
        self.fps_timer = QTimer()
        self.fps_timer.timeout.connect(self.update_fps)
        self.fps_timer.start(1000)  # Update every second
        
    def toggle_camera(self):
        """Start or stop the camera"""
        if self.thread.isRunning():
            self.thread.stop()
            self.start_button.setText("Start Camera")
            self.status_label.setText("Status: Stopped")
        else:
            self.thread.start()
            self.start_button.setText("Stop Camera")
            
    def video_started(self):
        """Called when video thread starts"""
        self.status_label.setText("Status: Running")
        
    def video_stopped(self):
        """Called when video thread stops"""
        self.status_label.setText("Status: Stopped")
        
    def update_image(self, frame):
        """Update the video display with new frame"""
        # Convert frame to QImage
        rgb_image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_image.shape
        bytes_per_line = ch * w
        qt_image = QImage(rgb_image.data, w, h, bytes_per_line, QImage.Format_RGB888)
        
        # Scale image to fit label
        scaled_pixmap = QPixmap.fromImage(qt_image).scaled(
            self.video_label.width(), self.video_label.height(), 
            Qt.KeepAspectRatio)
        
        self.video_label.setPixmap(scaled_pixmap)
        
        # Update face count
        faces = self.detector.detect_faces(frame)
        self.face_count_label.setText(f"Faces detected: {len(faces)}")
        
        self.frame_count += 1
        
    def update_confidence(self, value):
        """Update confidence threshold"""
        confidence = value / 100.0
        self.confidence_label
