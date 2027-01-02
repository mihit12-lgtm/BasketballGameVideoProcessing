#!/usr/bin/env python3
"""
Diagnostic script to see what objects are detected in the video.
"""

import cv2
import numpy as np
from ultralytics import YOLO
import torch

model = YOLO("yolov8l.pt")
device = 'mps' if torch.backends.mps.is_available() else 'cpu'

cap = cv2.VideoCapture("input_videos/676767.mp4")

# Check first few frames
for frame_count in range(0, 300, 30):
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_count)
    ret, frame = cap.read()
    if not ret:
        continue
    
    timestamp = frame_count / 30
    
    results = model.track(frame, persist=True, conf=0.25, device=device, verbose=False, tracker="bytetrack.yaml")
    
    if results[0].boxes is not None:
        boxes = results[0].boxes
        classes = boxes.cls.cpu().numpy()
        names = results[0].names
        
        class_counts = {}
        for cls_id in classes:
            name = names.get(int(cls_id), f"unknown_{int(cls_id)}")
            class_counts[name] = class_counts.get(name, 0) + 1
        
        print(f"t={timestamp:.1f}s: {class_counts}")

cap.release()