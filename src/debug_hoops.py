#!/usr/bin/env python3
"""
Debug script to visualize hoop detection zones on the video.
"""

import cv2
import numpy as np
from ultralytics import YOLO
import torch

# Config for 640x360 video - adjust these values for your video
HOOP_ROI = (400, 50, 200, 200)  # x, y, w, h in normalized (0-1000)
RIM_BOX_WIDTH = 120
RIM_BOX_HEIGHT = 30
NET_ZONE_WIDTH = 100
NET_ZONE_HEIGHT = 80

def visualize_hoops(frame, frame_width, frame_height):
    """Draw hoop detection zones on frame."""
    # Convert normalized to pixel coordinates
    hoop_x = int(HOOP_ROI[0] * frame_width / 1000)
    hoop_y = int(HOOP_ROI[1] * frame_height / 1000)
    hoop_w = int(HOOP_ROI[2] * frame_width / 1000)
    hoop_h = int(HOOP_ROI[3] * frame_height / 1000)
    
    rim_cx = hoop_x + hoop_w // 2
    rim_cy = hoop_y + hoop_h // 2
    
    # Rim box
    rim_x1 = rim_cx - RIM_BOX_WIDTH // 2
    rim_y1 = rim_cy - RIM_BOX_HEIGHT // 2
    rim_x2 = rim_cx + RIM_BOX_WIDTH // 2
    rim_y2 = rim_cy + RIM_BOX_HEIGHT // 2
    
    # Net zone
    net_x1 = rim_cx - NET_ZONE_WIDTH // 2
    net_y1 = rim_cy - NET_ZONE_HEIGHT // 2
    net_x2 = rim_cx + NET_ZONE_WIDTH // 2
    net_y2 = rim_cy + NET_ZONE_HEIGHT // 2
    
    # Draw zones
    cv2.rectangle(frame, (hoop_x, hoop_y), (hoop_x + hoop_w, hoop_y + hoop_h), (255, 0, 0), 2)
    cv2.rectangle(frame, (rim_x1, rim_y1), (rim_x2, rim_y2), (0, 255, 0), 2)
    cv2.rectangle(frame, (net_x1, net_y1), (net_x2, net_y2), (0, 0, 255), 2)
    
    # Labels
    cv2.putText(frame, "Hoop ROI", (hoop_x, hoop_y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)
    cv2.putText(frame, "Rim Box", (rim_x1, rim_y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    cv2.putText(frame, "Net Zone", (net_x1, net_y2 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
    
    return frame, (rim_x1, rim_y1, rim_x2, rim_y2), (net_x1, net_y1, net_x2, net_y2)

def main():
    cap = cv2.VideoCapture("input_videos/676767.mp4")
    
    if not cap.isOpened():
        print("Could not open video")
        return
    
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    
    print(f"Video: {width}x{height}, {fps} FPS")
    print(f"Hoop ROI normalized: {HOOP_ROI}")
    print(f"Hoop ROI pixels: x={int(HOOP_ROI[0]*width/1000)}, y={int(HOOP_ROI[1]*height/1000)}, w={int(HOOP_ROI[2]*width/1000)}, h={int(HOOP_ROI[3]*height/1000)}")
    
    model = YOLO("yolov8l.pt")
    device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    
    frame_count = 0
    ball_positions = []
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Process every 30 frames (once per second)
        if frame_count % 30 == 0:
            # Visualize hoop zones
            frame, rim_box, net_zone = visualize_hoops(frame, width, height)
            
            # Detect ball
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
                        ball_positions.append((frame_count / fps, ball_cx, ball_cy))
                        
                        # Check if ball is in zones
                        in_rim = rim_box[0] <= ball_cx <= rim_box[2] and rim_box[1] <= ball_cy <= rim_box[3]
                        in_net = net_zone[0] <= ball_cx <= net_zone[2] and net_zone[1] <= ball_cy <= net_zone[3]
                        
                        # Draw ball position
                        cv2.circle(frame, (ball_cx, ball_cy), 10, (255, 255, 0), -1)
                        if in_rim:
                            cv2.putText(frame, "IN RIM!", (ball_cx, ball_cy - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                        if in_net:
                            cv2.putText(frame, "IN NET!", (ball_cx, ball_cy - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            
            # Show frame
            cv2.imshow("Hoop Debug", frame)
            if cv2.waitKey(100) & 0xFF == ord('q'):
                break
        
        frame_count += 1
    
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()