#!/usr/bin/env python3
"""
YOLO Face Detection with PyQt5 GUI
Main entry point for the application
"""

import sys
import os
from face_detection_gui import main

if __name__ == "__main__":
    print("Starting YOLO Face Detection Application...")
    print("Make sure your webcam is connected and accessible.")
    main()
