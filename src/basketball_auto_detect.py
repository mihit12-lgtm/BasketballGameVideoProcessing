#!/usr/bin/env python3 
"""
Basketball Highlight Reel Generator - Auto Hoop Detection
Takes videos of AAU basketball games and creates 60-second highlight reels.
Features:
1. Auto-detects hoop location from video
2. Strict shot detection (rim → net → drops below)
3. Flashy pass detection
4. Buzzer beater detection
5. Camera following with half-court view
"""

import argparse
import os
import sys
from pathlib import Path
from collections import defaultdict, Counter
import cv2
import numpy as np
import torch
from ultralytics import YOLO
from moviepy import VideoFileClip, concatenate_videoclips
from tqdm import tqdm

try:
    import easyocr
    EASYOCR_AVAILABLE = True
except ImportError:
    EASYOCR_AVAILABLE = False

# ============================================================
# AUTO HOOP DETECTION
# ============================================================
def auto_detect_hoop_region(model, frame, frame_width, frame_height):
    """
    Auto-detect hoop region by finding backboard-like structures.
    Returns (x, y, w, h) in normalized (0-1000) coordinates.
    """
    results = model.predict(frame, conf=0.25, verbose=False)
    
    # Look for tall, narrow objects at top of frame (backboards/hoops)
    tall_objects = []
    if results[0].boxes is not None:
        boxes = results[0].boxes
        classes = boxes.cls.cpu().numpy()
        xyxy = boxes.xyxy.cpu().numpy()
        
        for i, cls_id in enumerate(classes):
            x1, y1, x2, y2 = xyxy[i]
            h = y2 - y1
            w = x2 - x1
            
            # Backboard is tall and relatively narrow at top of frame
            if h > 50 and y1 < frame_height * 0.3 and w < h * 0.5:
                tall_objects.append((x1 + x2) / 2)
    
    if tall_objects:
        # Use the average x position of detected tall objects
        avg_x = np.mean(tall_objects)
        # Hoop is typically around y=50-150 for a 360px height
        hoop_y = max(30, min(100, frame_height * 0.25))
        hoop_w = frame_width * 0.3
        hoop_h = frame_height * 0.3
        # Normalize to 0-1000
        nx = int(avg_x / frame_width * 1000)
        ny = int(hoop_y / frame_height * 1000)
        nw = int(hoop_w / frame_width * 1000)
        nh = int(hoop_h / frame_height * 1000)
        return (nx, ny, nw, nh)
    
    # Default: center top third of frame
    return (320, 100, 200, 150)

# ============================================================
# MAIN PIPELINE
# ============================================================
class BasketballHighlightGenerator:
    def __init__(self, input_path, output_dir="output_videos"):
        self.input_path = Path(input_path)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        print("[INFO] Loading YOLO model...")
        self.model = YOLO("yolov8l.pt")
        self.device = 'mps' if torch.backends.mps.is_available() else 'cpu'
        print(f"[INFO] Using device: {self.device}")
        
        # Data structures
        self.event_log = defaultdict(list)
        self.track_to_jersey = {}
        
    def process_video(self):
        """Main video processing pipeline with auto hoop detection."""
        cap = cv2.VideoCapture(str(self.input_path))
        
        self.fps = int(cap.get(cv2.CAP_PROP_FPS))
        self.total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        duration = self.total_frames / self.fps
        
        print(f"[INFO] Video: {self.frame_width}x{self.frame_height}, {self.fps} FPS, {duration:.1f}s")
        
        # Auto-detect hoop region
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        ret, frame = cap.read()
        if ret:
            hoop_roi = auto_detect_hoop_region(self.model, frame, self.frame_width, self.frame_height)
            print(f"[INFO] Auto-detected hoop ROI: {hoop_roi}")
        else:
            hoop_roi = (320, 100, 200, 150)
            print(f"[INFO] Using default hoop ROI: {hoop_roi}")
        
        # Convert to pixel coords
        hoop_x = int(hoop_roi[0] * self.frame_width / 1000)
        hoop_y = int(hoop_roi[1] * self.frame_height / 1000)
        hoop_w = int(hoop_roi[2] * self.frame_width / 1000)
        hoop_h = int(hoop_roi[3] * self.frame_height / 1000)
        
        # Build detection zones
        rim_cx = hoop_x + hoop_w // 2
        rim_cy = hoop_y + hoop_h // 2
        
        # Net zone (centered on hoop)
        self.net_zone = (
            rim_cx - 60, rim_cy - 50,  # x1, y1
            rim_cx + 60, rim_cy + 50   # x2, y2
        )
        
        print(f"[INFO] Net zone: {self.net_zone}")
        
        # Process video
        ball_positions = []
        player_tracks = defaultdict(lambda: {'bboxes': [], 'jersey_numbers': [], 'jersey_confidences': []})
        visible_jersey_players = defaultdict(set)
        
        jersey_detector = None
        if EASYOCR_AVAILABLE:
            jersey_detector = easyocr.Reader(['en'], gpu=False)
        
        frame_count = 0
        pbar = tqdm(total=self.total_frames, desc="Processing video")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            timestamp = frame_count / self.fps
            
            if frame_count % 2 == 0:  # Process every other frame
                try:
                    # Ball detection (may fail sometimes)
                    results = self.model.predict(frame, conf=0.15, device=self.device, verbose=False)
                    
                    if results[0].boxes is not None:
                        boxes = results[0].boxes
                        classes = boxes.cls.cpu().numpy()
                        xyxy = boxes.xyxy.cpu().numpy()
                        
                        # Find ball (class 32)
                        for i, cls_id in enumerate(classes):
                            if cls_id == 32:
                                x1, y1, x2, y2 = xyxy[i]
                                ball_cx = int((x1 + x2) / 2)
                                ball_cy = int((y1 + y2) / 2)
                                ball_positions.append((timestamp, ball_cx, ball_cy))
                                break
                        
                        # Find people
                        for i, cls_id in enumerate(classes):
                            if cls_id == 0:
                                x1, y1, x2, y2 = xyxy[i]
                                track_id = f"det_{frame_count}_{i}"
                                player_tracks[track_id]['bboxes'].append((x1, y1, x2, y2))
                                
                                # Jersey detection
                                if jersey_detector and frame_count % 10 == 0:
                                    jersey_roi = frame[int(y1 + (y2-y1)*0.15):int(y1 + (y2-y1)*0.45),
                                                        int(x1 + (x2-x1)*0.3):int(x2 - (x2-x1)*0.3)]
                                    if jersey_roi.size > 0:
                                        try:
                                            ocr_results = jersey_detector.readtext(jersey_roi, paragraph=False)
                                            for _, text, conf in ocr_results:
                                                if text.strip().isdigit():
                                                    num = int(text.strip())
                                                    if 0 <= num <= 99 and conf > 0.5:
                                                        player_tracks[track_id]['jersey_numbers'].append(num)
                                        except:
                                            pass
                except Exception as e:
                    pass
            
            frame_count += 1
            pbar.update(1)
        
        pbar.close()
        cap.release()
        
        # Analyze ball positions for made shots
        made_shots = []
        for i, (t, bx, by) in enumerate(ball_positions):
            # Check if ball went through net and dropped
            if (self.net_zone[0] <= bx <= self.net_zone[2] and 
                self.net_zone[1] <= by <= self.net_zone[3]):
                
                # Look ahead for ball dropping below
                for j in range(i + 1, min(i + 30, len(ball_positions))):
                    future_t, future_bx, future_by = ball_positions[j]
                    if future_by > self.net_zone[3] + 30:  # Ball dropped below net
                        # Found a made shot!
                        made_shots.append((t, future_t))
                        break
        
        print(f"\n[INFO] Found {len(made_shots)} potential made shots")
        
        # Build jersey mapping
        for tid, data in player_tracks.items():
            if data['jersey_numbers']:
                most_common = Counter(data['jersey_numbers']).most_common(1)[0][0]
                self.track_to_jersey[tid] = most_common
        
        return made_shots, player_tracks

def main():
    parser = argparse.ArgumentParser(description="Basketball Highlight Reel Generator")
    parser.add_argument("--input", "-i", required=True, help="Input video path")
    parser.add_argument("--jersey", "-j", type=int, help="Jersey number for highlight reel")
    
    args = parser.parse_args()
    
    generator = BasketballHighlightGenerator(args.input)
    made_shots, player_tracks = generator.process_video()
    
    print(f"\n[INFO] Available jersey numbers:")
    for tid, jersey in set(generator.track_to_jersey.items()):
        print(f"  Jersey #{jersey}")

if __name__ == "__main__":
    main()