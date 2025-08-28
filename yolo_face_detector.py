import cv2
import numpy as np
from ultralytics import YOLO
import torch

class YoloFaceDetector:
    def __init__(self, model_path='yolov8n-face.pt', confidence=0.5):
        """
        Initialize YOLO face detector
        
        Args:
            model_path: Path to YOLO face detection model
            confidence: Minimum confidence threshold for detections
        """
        self.confidence = confidence
        self.model = None
        self.load_model(model_path)
        
    def load_model(self, model_path):
        """Load YOLO model for face detection"""
        try:
            # Try to load custom face detection model
            self.model = YOLO(model_path)
            print(f"Loaded YOLO model from {model_path}")
        except Exception as e:
            print(f"Error loading model {model_path}: {e}")
            print("Using default YOLOv8n model...")
            # Fallback to default YOLOv8n (will detect persons, not specifically faces)
            self.model = YOLO('yolov8n.pt')
    
    def detect_faces(self, frame):
        """
        Detect faces in the given frame
        
        Args:
            frame: OpenCV image frame
            
        Returns:
            List of detections, each containing [x1, y1, x2, y2, confidence]
        """
        if self.model is None:
            return []
        
        # Run inference
        results = self.model(frame, conf=self.confidence)
        
        faces = []
        
        # Process results
        for result in results:
            boxes = result.boxes
            if boxes is not None:
                for box in boxes:
                    # Get box coordinates
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    conf = box.conf[0].cpu().numpy()
                    
                    # For face detection, we want class 0 (person) if using general model
                    # or any detection if using face-specific model
                    faces.append([int(x1), int(y1), int(x2), int(y2), float(conf)])
        
        return faces
    
    def draw_detections(self, frame, faces, draw_handsome_filter=False):
        """
        Draw face detections on the frame
        
        Args:
            frame: OpenCV image frame
            faces: List of face detections
            draw_handsome_filter: Whether to apply handsome face overlay
            
        Returns:
            Frame with detections drawn
        """
        output_frame = frame.copy()
        
        for face in faces:
            x1, y1, x2, y2, conf = face
            
            if draw_handsome_filter:
                # Apply "handsome face" filter - golden frame overlay
                self._apply_handsome_filter(output_frame, x1, y1, x2, y2)
            else:
                # Standard bounding box
                cv2.rectangle(output_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(output_frame, f'Face: {conf:.2f}', (x1, y1-10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        return output_frame
    
    def _apply_handsome_filter(self, frame, x1, y1, x2, y2):
        """Apply handsome face overlay with golden frame"""
        # Draw golden frame
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 215, 255), 3)
        
        # Add corner decorations
        corner_length = 20
        thickness = 3
        
        # Top-left corner
        cv2.line(frame, (x1, y1), (x1 + corner_length, y1), (0, 215, 255), thickness)
        cv2.line(frame, (x1, y1), (x1, y1 + corner_length), (0, 215, 255), thickness)
        
        # Top-right corner
        cv2.line(frame, (x2, y1), (x2 - corner_length, y1), (0, 215, 255), thickness)
        cv2.line(frame, (x2, y1), (x2, y1 + corner_length), (0, 215, 255), thickness)
        
        # Bottom-left corner
        cv2.line(frame, (x1, y2), (x1 + corner_length, y2), (0, 215, 255), thickness)
        cv2.line(frame, (x1, y2), (x1, y2 - corner_length), (0, 215, 255), thickness)
        
        # Bottom-right corner
        cv2.line(frame, (x2, y2), (x2 - corner_length, y2), (0, 215, 255), thickness)
        cv2.line(frame, (x2, y2), (x2, y2 - corner_length), (0, 215, 255), thickness)
        
        # Add "Handsome" text
        text = "✨ HANDSOME ✨"
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.7
        text_size = cv2.getTextSize(text, font, font_scale, 2)[0]
        text_x = x1 + (x2 - x1 - text_size[0]) // 2
        text_y = y1 - 15
        
        # Add text background
        cv2.rectangle(frame, (text_x - 5, text_y - text_size[1] - 5), 
                     (text_x + text_size[0] + 5, text_y + 5), (0, 0, 0), -1)
        
        # Add text
        cv2.putText(frame, text, (text_x, text_y), font, font_scale, (0, 215, 255), 2)
