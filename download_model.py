import os
import urllib.request
from ultralytics import YOLO

def download_yolo_face_model():
    """Download YOLO face detection model"""
    print("Downloading YOLO face detection model...")
    
    # Use YOLOv8n as fallback (detects persons)
    try:
        model = YOLO('yolov8n.pt')
        print("YOLOv8n model loaded successfully (person detection)")
        return True
    except Exception as e:
        print(f"Error downloading YOLOv8n: {e}")
        return False

if __name__ == "__main__":
    download_yolo_face_model()
