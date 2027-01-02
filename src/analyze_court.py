#!/usr/bin/env python3
"""
Analyze the court layout to find hoop positions.
"""

import cv2
import numpy as np
from ultralytics import YOLO
import torch

model = YOLO("yolov8l.pt")
device = 'mps' if torch.backends.mps.is_available() else 'cpu'

cap = cv2.VideoCapture("input_videos/676767.mp4")

# Sample frames to find where hoops/backboards are
# Hoops in basketball are typically at the top of the image (y small)
# Let's look for backboards (they're usually the tallest structures at y=0 to y=100)

backboard_positions = []

for frame_count in [0, 100, 200, 500, 1000, 2000, 3000]:
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_count)
    ret, frame = cap.read()
    if not ret:
        continue
    
    # Detect with very low confidence
    results = model.predict(frame, conf=0.15, device=device, verbose=False)
    
    if results[0].boxes is not None:
        boxes = results[0].boxes
        classes = boxes.cls.cpu().numpy()
        xyxy = boxes.xyxy.cpu().numpy()
        
        for i, cls_id in enumerate(classes):
            x1, y1, x2, y2 = xyxy[i]
            h = y2 - y1
            w = x2 - x1
            
            # Look for tall, relatively thin objects (backboards)
            # Also sports ball for reference
            if cls_id == 32:  # Sports ball
                ball_cx = int((x1 + x2) / 2)
                ball_cy = int((y1 + y2) / 2)
                # Check if ball is near top (potential shot)
                if ball_cy < 150:  # Near hoop area
                    print(f"t={frame_count/30:.1f}s: Ball near top at ({ball_cx}, {ball_cy})")

cap.release()

# The hoop should be around y=50-100 for a typical basketball court view
# Let's check where players cluster (that's where the hoop focus is)

cap = cv2.VideoCapture("input_videos/676767.mp4")
player_y_positions = []

for frame_count in range(0, min(5000, int(cap.get(cv2.CAP_PROP_FRAME_COUNT))), 30):
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_count)
    ret, frame = cap.read()
    if not ret:
        continue
    
    results = model.predict(frame, conf=0.25, device=device, verbose=False)
    
    if results[0].boxes is not None:
        boxes = results[0].boxes
        classes = boxes.cls.cpu().numpy()
        xyxy = boxes.xyxy.cpu().numpy()
        
        for i, cls_id in enumerate(classes):
            if cls_id == 0:  # Person
                x1, y1, x2, y2 = xyxy[i]
                player_y_positions.append((frame_count / 30, (y1 + y2) / 2))

cap.release()

# Analyze player positions to find court focus
if player_y_positions:
    y_vals = [p[1] for p in player_y_positions]
    print(f"\nPlayer Y positions (0=bottom, 360=top):")
    print(f"  Min Y: {min(y_vals):.1f}")
    print(f"  Max Y: {max(y_vals):.1f}")
    print(f"  Avg Y: {np.mean(y_vals):.1f}")
    
    # If avg Y is around 200-300, hoop should be around y=50-100
    # If avg Y is around 50-150, hoop should be around y=250-300 (other side)
    
    # For a typical court view, hoop is at top
    print(f"\nSuggested hoop ROI (for 640x360):")
    print(f"  Hoop y position should be around 50-100 pixels from top")