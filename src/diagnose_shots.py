#!/usr/bin/env python3
"""
Diagnostic script to analyze ball positions and shot detection.
"""

import cv2
import numpy as np
from ultralytics import YOLO
import torch
from collections import defaultdict

# Config - for 640x360 video
HOOP_ROI = (400, 50, 200, 200)  # normalized (0-1000)
RIM_BOX_WIDTH = 120
RIM_BOX_HEIGHT = 30
NET_ZONE_WIDTH = 100
NET_ZONE_HEIGHT = 80

def get_hoop_zones(frame_width, frame_height):
    hoop_x = int(HOOP_ROI[0] * frame_width / 1000)
    hoop_y = int(HOOP_ROI[1] * frame_height / 1000)
    hoop_w = int(HOOP_ROI[2] * frame_width / 1000)
    hoop_h = int(HOOP_ROI[3] * frame_height / 1000)
    
    rim_cx = hoop_x + hoop_w // 2
    rim_cy = hoop_y + hoop_h // 2
    
    rim_box = (rim_cx - RIM_BOX_WIDTH // 2, rim_cy - RIM_BOX_HEIGHT // 2,
               rim_cx + RIM_BOX_WIDTH // 2, rim_cy + RIM_BOX_HEIGHT // 2)
    
    net_zone = (rim_cx - NET_ZONE_WIDTH // 2, rim_cy - NET_ZONE_HEIGHT // 2,
                rim_cx + NET_ZONE_WIDTH // 2, rim_cy + NET_ZONE_HEIGHT // 2)
    
    return rim_box, net_zone

def analyze_video():
    cap = cv2.VideoCapture("input_videos/676767.mp4")
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total_frames / fps
    
    print(f"Video: {width}x{height}, {fps} FPS, {duration:.1f}s")
    
    rim_box, net_zone = get_hoop_zones(width, height)
    print(f"Rim box pixels: {rim_box}")
    print(f"Net zone pixels: {net_zone}")
    
    model = YOLO("yolov8l.pt")
    device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    
    ball_positions = []
    
    # Sample every 10 frames (3x per second)
    for frame_count in range(0, min(1000, total_frames), 10):
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_count)
        ret, frame = cap.read()
        if not ret:
            continue
        
        timestamp = frame_count / fps
        
        try:
            results = model.track(frame, persist=True, conf=0.35, device=device, verbose=False, tracker="bytetrack.yaml")
            
            if results[0].boxes is not None:
                boxes = results[0].boxes
                classes = boxes.cls.cpu().numpy()
                xyxy = boxes.xyxy.cpu().numpy()
                
                for i, cls_id in enumerate(classes):
                    if cls_id == 32:  # Sports ball
                        x1, y1, x2, y2 = xyxy[i]
                        ball_cx = int((x1 + x2) / 2)
                        ball_cy = int((y1 + y2) / 2)
                        ball_positions.append((timestamp, ball_cx, ball_cy))
                        
                        in_rim = rim_box[0] <= ball_cx <= rim_box[2] and rim_box[1] <= ball_cy <= rim_box[3]
                        in_net = net_zone[0] <= ball_cx <= net_zone[2] and net_zone[1] <= ball_cy <= net_zone[3]
                        
                        if in_rim or in_net:
                            print(f"  t={timestamp:.1f}s: ball at ({ball_cx}, {ball_cy}) in_rim={in_rim} in_net={in_net}")
        except Exception as e:
            pass
    
    cap.release()
    
    print(f"\nTotal ball positions detected: {len(ball_positions)}")
    
    # Check for ball going through net
    for i, (t, bx, by) in enumerate(ball_positions):
        if net_zone[0] <= bx <= net_zone[2] and net_zone[1] <= by <= net_zone[3]:
            print(f"  Ball in net zone at t={t:.1f}s")
    
    return ball_positions

if __name__ == "__main__":
    analyze_video()