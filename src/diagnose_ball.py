#!/usr/bin/env python3
"""
Diagnostic script to find the ball in the video.
"""

import cv2
import numpy as np
from ultralytics import YOLO
import torch

model = YOLO("yolov8l.pt")
device = 'mps' if torch.backends.mps.is_available() else 'cpu'

# First, let's run detection on a frame without tracking to see all objects
cap = cv2.VideoCapture("input_videos/676767.mp4")

# Check many frames
ball_detected_anywhere = False
ball_positions = []

for frame_count in range(0, min(5000, int(cap.get(cv2.CAP_PROP_FRAME_COUNT))), 50):
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_count)
    ret, frame = cap.read()
    if not ret:
        continue
    
    # Use detect instead of track for better ball detection
    results = model.predict(frame, conf=0.1, device=device, verbose=False)
    
    if results[0].boxes is not None:
        boxes = results[0].boxes
        classes = boxes.cls.cpu().numpy()
        
        for cls_id in classes:
            if cls_id == 32:  # Sports ball
                ball_detected_anywhere = True
                # Get ball position
                xyxy = boxes.xyxy.cpu().numpy()
                for i, c in enumerate(classes):
                    if c == 32:
                        x1, y1, x2, y2 = xyxy[i]
                        ball_cx = int((x1 + x2) / 2)
                        ball_cy = int((y1 + y2) / 2)
                        ball_positions.append((frame_count / 30, ball_cx, ball_cy))
                        print(f"Ball detected at t={frame_count/30:.1f}s, pos=({ball_cx}, {ball_cy})")

cap.release()

print(f"\nTotal ball detections: {len(ball_positions)}")

if not ball_detected_anywhere:
    print("No balls detected! Trying with lower confidence...")
    # Try with even lower confidence
    cap = cv2.VideoCapture("input_videos/676767.mp4")
    for frame_count in range(0, min(1000, int(cap.get(cv2.CAP_PROP_FRAME_COUNT))), 100):
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_count)
        ret, frame = cap.read()
        if not ret:
            continue
        
        results = model.predict(frame, conf=0.05, device=device, verbose=False)
        
        if results[0].boxes is not None:
            boxes = results[0].boxes
            classes = boxes.cls.cpu().numpy()
            print(f"t={frame_count/30:.1f}s: classes = {list(classes)}")
    cap.release()