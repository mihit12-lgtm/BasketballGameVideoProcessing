#!/usr/bin/env python3 
"""
Basketball Highlight Reel Generator - MVP
------------------------------------------
Takes a video of an AAU basketball game and creates 60-second
highlight reels per player.

Pipeline:
1. YOLOv8 player detection
2. ByteTrack player tracking
4. Event detection heuristics (shots)
5. Clip extraction per player
6. Concatenation into 60-second reels

Usage:
    python src/basketball_highlights.py --input input_videos/game.mp4
"""

import argparse
import os
import sys
import re
import tempfile
import shutil
import signal
import time
import threading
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
try:
    import yt_dlp
    YT_DLP_AVAILABLE = True
except ImportError:
    YT_DLP_AVAILABLE = False

# ============================================================
# CONFIGURATION
# ============================================================
CONFIG = {
    "model_size": "yolov8l.pt",        # yolo model (n, s, m, l, x)
    "confidence_threshold": 0.35,       # min confidence for detections
    "clip_duration": 4.0,              # seconds per highlight clip
    "padding_before": 1.5,             # seconds before event
    "padding_after": 2.5,              # seconds after event
    "total_highlight_duration": 60,    # total seconds per player reel
    "max_clips_per_player": 20,        # max clips to consider per player
    "frame_skip": 2,                   # process every Nth frame for speed
    "min_player_area": 2000,           # min pixel area to consider a player
    # Hoop ROIs as (x, y, w, h) in normalized coordinates (0-1000)
    # hoop_roi_near: hoop closest to camera (facing camera)
    # hoop_roi_far: hoop farthest from camera (facing away - backboard visible)
    "hoop_roi_near": (400, 50, 200, 200),
    "hoop_roi_far": (400, 50, 200, 200),
    "ball_class_id": 32,               # COCO class ID for sports ball
    "jersey_min_confidence": 0.5,      # min OCR confidence for jersey number
    "jersey_min_frames": 1,            # min frames with readable jersey
    "max_players_under_hoop": 2,       # max players allowed under hoop for clean shot
    "max_visible_jersey_players": 13,  # max players with visible jersey to consider shots
    # Rim box dimensions (normalized 0-1000)
    "rim_box_width": 120,              # width of rim box
    "rim_box_height": 30,              # height of rim box (thin horizontal band)
    # Net zone dimensions (normalized 0-1000)
    "net_zone_width": 100,             # width of net zone (slightly narrower than rim)
    "net_zone_height": 80,             # height of net zone below rim
    # Arc detection parameters
    "arc_min_apex_height": 80,         # min vertical distance from release to apex (normalized)
    "arc_min_total_height": 120,       # min total vertical travel (release to below rim)
    "arc_min_frames": 5,               # min frames of ball tracking for arc detection
    # Backboard detection
    "backboard_zone_width": 140,       # width of backboard zone
    "backboard_zone_height": 100,      # height of backboard zone
}


# ============================================================
# YOUTUBE DOWNLOAD HELPER
# ============================================================
def is_youtube_url(path_or_url):
    """Check if the input is a YouTube URL."""
    youtube_regex = (
        r'(https?://)?(www\.)?'
        r'(youtube|youtu|youtube-nocookie)\.(com|be)/'
        r'(watch\?v=|embed/|v/|.+\?v=)?([^&=%\?]{11})'
    )
    return bool(re.match(youtube_regex, path_or_url))


def _find_browser_cookies():
    """Try to find browser cookies on macOS for YouTube authentication."""
    import subprocess
    import shutil
    
    # Check which browsers are available
    browsers = []
    for browser, path in [
        ('chrome', os.path.expanduser('~/Library/Application Support/Google/Chrome')),
        ('brave', os.path.expanduser('~/Library/Application Support/BraveSoftware/Brave-Browser')),
        ('firefox', os.path.expanduser('~/Library/Application Support/Firefox')),
        ('safari', os.path.expanduser('~/Library/Cookies')),
        ('edge', os.path.expanduser('~/Library/Application Support/Microsoft Edge')),
    ]:
        if os.path.exists(path):
            browsers.append(browser)
    
    return browsers


def download_youtube_video(url, output_dir="downloads"):
    """Download a YouTube video and return the local file path."""
    import random
    import subprocess
    
    print(f"[INFO] Downloading YouTube video: {url}")
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Check available browsers for cookie extraction
    available_browsers = _find_browser_cookies()
    
    # Try updating yt-dlp first
    print("  Checking for yt-dlp updates...")
    try:
        result = subprocess.run(
            [sys.executable, '-m', 'pip', 'install', '--upgrade', 'yt-dlp'],
            capture_output=True, timeout=30, text=True
        )
        if 'Successfully installed' in result.stdout:
            print("  yt-dlp updated!")
            import importlib
            importlib.reload(yt_dlp)
        else:
            print("  yt-dlp is up to date.")
    except Exception:
        pass
    
    # Build cookie extraction args if browsers are available
    cookie_args = {}
    if available_browsers:
        preferred = ['chrome', 'brave', 'firefox', 'edge', 'safari']
        for browser in preferred:
            if browser in available_browsers:
                print(f"  Using cookies from {browser} for YouTube authentication...")
                cookie_args = {'cookiesfrombrowser': (browser,)}
                break
    
    # Base options
    base_opts = {
        'format': 'worst[ext=mp4]/best[ext=mp4]',
        'outtmpl': str(output_path / '%(title)s.%(ext)s'),
        'quiet': True,
        'no_warnings': True,
        'extract_flat': False,
        'http_headers': {
            'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36',
            'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8',
            'Accept-Language': 'en-US,en;q=0.5',
        },
    }
    
    # Try multiple strategies
    last_error = None
    strategies = []
    
    # Strategy 1: Try with browser cookies (most likely to work)
    if cookie_args:
        strategies.append(('with browser cookies', {**base_opts, **cookie_args}))
    
    # Strategy 2: Default options
    strategies.append(('default', base_opts))
    
    # Strategy 3: TV client (sometimes works)
    strategies.append(('tv client', {
        **base_opts,
        'extractor_args': {'youtube': {'player_client': ['tv']}}
    }))
    
    # Strategy 4: Web client only
    strategies.append(('web client only', {
        **base_opts,
        'extractor_args': {'youtube': {'player_client': ['web']}}
    }))
    
    for strategy_name, opts in strategies:
        try:
            print(f"  Trying download strategy: {strategy_name}")
            with yt_dlp.YoutubeDL(opts) as ydl:
                info = ydl.extract_info(url, download=True)
                video_path = output_path / f"{info['title']}.mp4"
                
                if not video_path.exists():
                    for f in output_path.iterdir():
                        if f.stem == info['title']:
                            video_path = f
                            break
                
                print(f"  Downloaded: {video_path}")
                print(f"  Title: {info['title']}")
                print(f"  Duration: {info.get('duration', 'unknown')}s")
                return str(video_path)
        except Exception as e:
            last_error = e
            print(f"    {strategy_name} failed: {e}")
            continue
    
    # If all strategies failed, provide clear guidance
    print(f"\n[ERROR] YouTube download failed: {last_error}")
    print("\n" + "="*60)
    print("  YouTube is blocking the download.")
    print("="*60)
    print("""
  The most likely cause: **Python 3.9 uses LibreSSL 2.8.3**, which
  YouTube's CDN no longer supports. You need OpenSSL 1.1+.
  
  Quick fix — Install a newer Python version using Homebrew:
    1. Install Homebrew: /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
    2. Install Python 3.11: brew install python@3.11
    3. Recreate the venv: rm -rf venv && python3.11 -m venv venv
    4. Activate: source venv/bin/activate
    5. Install deps: pip install -r requirements.txt
    6. Run: python src/basketball_highlights.py --input "YOUR_YOUTUBE_URL"

  Alternative — Download the video manually:
    1. Open the YouTube URL in your browser (Safari/Chrome/Firefox)
    2. Use a download site like https://9xbuddy.com
    3. Save the .mp4 file to the 'input_videos' folder
    4. Run: python src/basketball_highlights.py --input input_videos/your_video.mp4
""")
    sys.exit(1)


# ============================================================
# TEAM CLASSIFICATION
# ============================================================
def classify_team(frame, bbox):
    """
    Classify a player's team based on jersey and shorts colors.
    
    Returns:
        'white_blue' if white jersey + blue shorts
        'black_blue' if black jersey + blue shorts
        'other' if doesn't match either team
    """
    x1, y1, x2, y2 = bbox
    h = y2 - y1
    w = x2 - x1
    
    if h < 30 or w < 30:
        return 'other'
    
    # Jersey region: upper 40% of bbox
    jersey_y1 = int(y1)
    jersey_y2 = int(y1 + h * 0.4)
    jersey_x1 = int(x1 + w * 0.15)
    jersey_x2 = int(x2 - w * 0.15)
    
    # Shorts region: lower 35% of bbox
    shorts_y1 = int(y1 + h * 0.55)
    shorts_y2 = int(y1 + h * 0.9)
    shorts_x1 = int(x1 + w * 0.1)
    shorts_x2 = int(x2 - w * 0.1)
    
    # Clamp to frame bounds
    jersey_y1 = max(0, jersey_y1)
    jersey_y2 = min(frame.shape[0], jersey_y2)
    jersey_x1 = max(0, jersey_x1)
    jersey_x2 = min(frame.shape[1], jersey_x2)
    shorts_y1 = max(0, shorts_y1)
    shorts_y2 = min(frame.shape[0], shorts_y2)
    shorts_x1 = max(0, shorts_x1)
    shorts_x2 = min(frame.shape[1], shorts_x2)
    
    if jersey_y2 <= jersey_y1 or jersey_x2 <= jersey_x1:
        return 'other'
    if shorts_y2 <= shorts_y1 or shorts_x2 <= shorts_x1:
        return 'other'
    
    jersey_roi = frame[jersey_y1:jersey_y2, jersey_x1:jersey_x2]
    shorts_roi = frame[shorts_y1:shorts_y2, shorts_x1:shorts_x2]
    
    if jersey_roi.size == 0 or shorts_roi.size == 0:
        return 'other'
    
    # Convert to HSV for better color analysis
    jersey_hsv = cv2.cvtColor(jersey_roi, cv2.COLOR_BGR2HSV)
    shorts_hsv = cv2.cvtColor(shorts_roi, cv2.COLOR_BGR2HSV)
    
    # Average brightness (V channel) for jersey
    jersey_v = np.mean(jersey_hsv[:, :, 2])
    
    # For blue detection in shorts: check hue range for blue (100-130 in OpenCV HSV)
    shorts_h = shorts_hsv[:, :, 0]
    shorts_s = shorts_hsv[:, :, 1]
    blue_pixels = np.sum((shorts_h >= 100) & (shorts_h <= 130) & (shorts_s > 30))
    total_shorts_pixels = shorts_hsv.shape[0] * shorts_hsv.shape[1]
    blue_ratio = blue_pixels / total_shorts_pixels if total_shorts_pixels > 0 else 0
    
    is_blue_shorts = blue_ratio > 0.20  # at least 20% of shorts pixels are blue (lowered threshold)
    
    # Jersey classification: white = high brightness, black = low brightness
    is_white_jersey = jersey_v > 120  # lowered threshold
    is_black_jersey = jersey_v < 100  # raised threshold
    
    if is_white_jersey and is_blue_shorts:
        return 'white_blue'
    elif is_black_jersey and is_blue_shorts:
        return 'black_blue'
    else:
        return 'other'


# ============================================================
# JERSEY NUMBER RECOGNITION
# ============================================================
class JerseyNumberDetector:
    """Detect jersey numbers on player backs using OCR."""
    
    def __init__(self):
        if not EASYOCR_AVAILABLE:
            print("[WARNING] EasyOCR not available. Install with: pip install easyocr")
            self.reader = None
        else:
            print("[INFO] Initializing EasyOCR for jersey number detection...")
            self.reader = easyocr.Reader(['en'], gpu=False)
            print("[INFO] EasyOCR initialized")
    
    def extract_jersey_region(self, frame, bbox):
        """
        Extract the jersey number region from a player bounding box.
        Jersey numbers are typically on the upper back.
        """
        x1, y1, x2, y2 = bbox
        h = y2 - y1
        w = x2 - x1
        
        # Jersey number region: upper middle of the back
        # Typically in the upper 35% of the player, centered horizontally
        jersey_y1 = int(y1 + h * 0.15)
        jersey_y2 = int(y1 + h * 0.45)
        jersey_x1 = int(x1 + w * 0.3)
        jersey_x2 = int(x2 - w * 0.3)
        
        # Clamp to frame bounds
        jersey_y1 = max(0, jersey_y1)
        jersey_y2 = min(frame.shape[0], jersey_y2)
        jersey_x1 = max(0, jersey_x1)
        jersey_x2 = min(frame.shape[1], jersey_x2)
        
        if jersey_y2 <= jersey_y1 or jersey_x2 <= jersey_x1:
            return None
        
        jersey_roi = frame[jersey_y1:jersey_y2, jersey_x1:jersey_x2]
        
        if jersey_roi.size == 0:
            return None
        
        return jersey_roi
    
    def detect_jersey_number(self, frame, bbox):
        """
        Detect jersey number from player bounding box.
        Returns (number, confidence) or (None, 0.0) if not detected.
        """
        if self.reader is None:
            return None, 0.0
        
        jersey_roi = self.extract_jersey_region(frame, bbox)
        if jersey_roi is None:
            return None, 0.0
        
        try:
            # Run OCR on jersey region
            results = self.reader.readtext(jersey_roi, paragraph=False)
            
            # Filter for numeric results
            for (bbox, text, confidence) in results:
                # Clean the text and check if it's a number
                text = text.strip()
                if text.isdigit():
                    # Jersey numbers are typically 0-99
                    num = int(text)
                    if 0 <= num <= 99:
                        return num, confidence
            
            return None, 0.0
        except Exception as e:
            return None, 0.0
    
    def get_jersey_visibility_score(self, frame, bbox):
        """
        Get a visibility score for the jersey number.
        Returns (has_visible_jersey, confidence, detected_number)
        """
        number, conf = self.detect_jersey_number(frame, bbox)
        
        if number is not None and conf >= CONFIG['jersey_min_confidence']:
            return True, conf, number
        
        return False, conf, None


# ============================================================
# HOOP / RIM / NET GEOMETRY
# ============================================================
class HoopGeometry:
    """
    Manages geometry for both hoops (near and far side of court).
    
    Each hoop has:
    - Rim box: thin horizontal rectangle at rim height
    - Net zone: rectangle below rim where net hangs
    - Backboard zone: rectangle behind/above rim
    """
    
    def __init__(self, frame_width, frame_height):
        self.frame_width = frame_width
        self.frame_height = frame_height
        
        # Build geometry for both hoops
        self.hoops = {
            'near': self._build_hoop('near'),
            'far': self._build_hoop('far'),
        }
    
    def _norm_to_pixel(self, nx, ny):
        """Convert normalized (0-1000) coords to pixel coords."""
        return (int(nx * self.frame_width / 1000), int(ny * self.frame_height / 1000))
    
    def _build_hoop(self, side):
        """
        Build hoop geometry for a given side.
        Returns dict with rim_box, net_zone, backboard_zone in pixel coords.
        """
        if side == 'near':
            roi = CONFIG['hoop_roi_near']
        else:
            roi = CONFIG['hoop_roi_far']
        
        hx, hy, hw, hh = roi
        rim_cx = hx + hw // 2
        rim_cy = hy + hh // 2
        
        # Rim box: thin horizontal band at rim height
        rim_w = CONFIG['rim_box_width']
        rim_h = CONFIG['rim_box_height']
        rim_box = (
            rim_cx - rim_w // 2,  # x1
            rim_cy - rim_h // 2,  # y1
            rim_cx + rim_w // 2,  # x2
            rim_cy + rim_h // 2,  # y2
        )
        
        # Net zone: centered on rim, extending above and below
        net_w = CONFIG['net_zone_width']
        net_h = CONFIG['net_zone_height']
        net_zone = (
            rim_cx - net_w // 2,  # x1
            rim_cy - net_h // 2,  # y1 (centered on rim)
            rim_cx + net_w // 2,  # x2
            rim_cy + net_h // 2,  # y2 (centered on rim)
        )
        
        # Backboard zone: above and behind rim
        bb_w = CONFIG['backboard_zone_width']
        bb_h = CONFIG['backboard_zone_height']
        backboard_zone = (
            rim_cx - bb_w // 2,  # x1
            rim_cy - bb_h,       # y1 (above rim)
            rim_cx + bb_w // 2,  # x2
            rim_cy,              # y2 (at rim top)
        )
        
        return {
            'rim_box': rim_box,
            'net_zone': net_zone,
            'backboard_zone': backboard_zone,
            'center': (rim_cx, rim_cy),
        }
    
    def get_active_hoop(self, tracks):
        """
        Determine which hoop is active (facing away from camera).
        Returns 'far' or 'near'.
        """
        # Count players below each hoop center
        far_cy = self.hoops['far']['center'][1]
        near_cy = self.hoops['near']['center'][1]
        
        players_below_far = 0
        players_below_near = 0
        total_players = 0
        
        for track in tracks:
            if track.get('class_id') != 0:
                continue
            x1, y1, x2, y2 = track['bbox']
            cy = (y1 + y2) / 2
            total_players += 1
            
            if cy > far_cy:
                players_below_far += 1
            if cy > near_cy:
                players_below_near += 1
        
        if total_players == 0:
            return 'far'  # default to far hoop
        
        # The hoop with more players below it is likely facing away
        # (camera sees the backboard side)
        far_ratio = players_below_far / total_players
        near_ratio = players_below_near / total_players
        
        if far_ratio > near_ratio:
            return 'far'
        else:
            return 'near'
    
    def is_ball_in_rim_box(self, bx, by, hoop_side):
        """Check if ball center is inside the rim box."""
        rim = self.hoops[hoop_side]['rim_box']
        return (rim[0] <= bx <= rim[2] and rim[1] <= by <= rim[3])
    
    def is_ball_in_net_zone(self, bx, by, hoop_side):
        """Check if ball center is inside the net zone."""
        net = self.hoops[hoop_side]['net_zone']
        return (net[0] <= bx <= net[2] and net[1] <= by <= net[3])
    
    def is_ball_in_backboard_zone(self, bx, by, hoop_side):
        """Check if ball center is in the backboard zone."""
        bb = self.hoops[hoop_side]['backboard_zone']
        return (bb[0] <= bx <= bb[2] and bb[1] <= by <= bb[3])
    
    def ball_passed_through_rim_and_net(self, ball_positions, hoop_side, timestamp, window=1.5):
        """
        Check if ball trajectory shows it passed through rim box then net zone
        and dropped below the net zone (confirming a made shot).
        
        A made shot requires:
        1. Ball enters rim box
        2. Ball enters net zone (below rim)
        3. Ball drops below the net zone (confirmed made)
        4. Ball moving downward throughout
        
        Returns (bool, confidence).
        """
        recent = [(t, x, y) for t, x, y in ball_positions 
                  if timestamp - t < window]
        
        if len(recent) < 3:
            return False, 0.0
        
        net = self.hoops[hoop_side]['net_zone']
        net_bottom_y = net[3]  # bottom edge of net zone (y goes down in image coords)
        
        # Track temporal sequence
        in_rim = False
        in_net = False
        below_net = False
        rim_time = None
        net_time = None
        below_time = None
        
        for t, bx, by in recent:
            if self.is_ball_in_rim_box(bx, by, hoop_side):
                in_rim = True
                if rim_time is None:
                    rim_time = t
            if self.is_ball_in_net_zone(bx, by, hoop_side):
                in_net = True
                if net_time is None:
                    net_time = t
            # Ball dropped below net zone (confirming made shot)
            if by > net_bottom_y + 20:
                below_net = True
                if below_time is None:
                    below_time = t
        
        # All three conditions must be met
        if not in_rim or not in_net or not below_net:
            return False, 0.0
        
        # Strict temporal order: rim -> net -> below
        if rim_time is None or net_time is None or below_time is None:
            return False, 0.0
        if not (rim_time < net_time < below_time):
            return False, 0.0
        
        # Check vertical movement downward through rim+net
        rim_positions = [(t, x, y) for t, x, y in recent 
                         if abs(t - rim_time) < 0.3]
        net_positions = [(t, x, y) for t, x, y in recent 
                         if abs(t - below_time) < 0.5]
        
        # Ball must be moving downward (y increasing)  
        moving_downward = True
        if len(rim_positions) >= 2:
            if rim_positions[0][2] >= rim_positions[-1][2]:
                moving_downward = False
        if len(net_positions) >= 2 and moving_downward:
            if net_positions[0][2] >= net_positions[-1][2]:
                moving_downward = False
        
        if not moving_downward:
            return False, 0.0
        
        return True, 0.95
    
    def ball_hit_backboard(self, ball_positions, hoop_side, timestamp, window=1.0):
        """
        Check if ball hit the backboard.
        Returns True if ball was in backboard zone.
        """
        recent = [(t, x, y) for t, x, y in ball_positions 
                  if timestamp - t < window]
        
        for t, bx, by in recent:
            if self.is_ball_in_backboard_zone(bx, by, hoop_side):
                return True
        
        return False


# ============================================================
# ARC DETECTOR
# ============================================================
class ArcDetector:
    """
    Detects if a ball trajectory has the characteristic arc of a basketball shot.
    
    A shot has:
    1. Upward movement from release point
    2. A clear apex (peak height)
    3. Downward movement toward hoop
    4. Sufficient vertical travel (not a flat pass)
    
    A pass/deflection typically has:
    - Flat trajectory (little vertical change)
    - No clear apex
    - Horizontal movement dominates
    """
    
    def __init__(self):
        self.min_apex_height = CONFIG['arc_min_apex_height']
        self.min_total_height = CONFIG['arc_min_total_height']
        self.min_frames = CONFIG['arc_min_frames']
    
    def detect_arc(self, ball_positions, timestamp, window=2.0):
        """
        Analyze ball trajectory for shot-like arc.
        
        Args:
            ball_positions: list of (timestamp, x, y) in normalized coords
            timestamp: current time
            window: time window to analyze (seconds)
        
        Returns:
            (is_shot, arc_score, apex_info) tuple
            arc_score: 0.0 (flat/pass) to 1.0 (perfect arc)
            apex_info: dict with apex_y, release_y, etc.
        """
        recent = [(t, x, y) for t, x, y in ball_positions 
                  if timestamp - t < window]
        
        if len(recent) < self.min_frames:
            return False, 0.0, None
        
        # Sort by time
        recent_sorted = sorted(recent, key=lambda p: p[0])
        
        # Extract y values
        y_vals = [p[2] for p in recent_sorted]
        x_vals = [p[1] for p in recent_sorted]
        
        # Find the apex (minimum y in image coords = highest point)
        apex_idx = np.argmin(y_vals)
        apex_y = y_vals[apex_idx]
        
        # Get release point (first position, should be low)
        release_y = y_vals[0]
        
        # Get end point (last position)
        end_y = y_vals[-1]
        
        # 1. Check vertical travel from release to apex
        release_to_apex = release_y - apex_y  # positive if ball went up
        
        # 2. Check total vertical travel (release to end)
        total_vertical = release_y - end_y  # positive if ball ended lower
        
        # 3. Check for clear apex (ball goes up then down)
        has_clear_apex = False
        if apex_idx > 0 and apex_idx < len(y_vals) - 1:
            # Ball was going up before apex
            before_apex = y_vals[:apex_idx]
            after_apex = y_vals[apex_idx + 1:]
            
            if len(before_apex) >= 1 and len(after_apex) >= 1:
                going_up = all(before_apex[i] >= before_apex[i+1] 
                              for i in range(len(before_apex)-1))
                going_down = all(after_apex[i] <= after_apex[i+1] 
                                for i in range(len(after_apex)-1))
                has_clear_apex = going_up and going_down
        
        # 4. Check horizontal vs vertical movement ratio
        total_horizontal = abs(x_vals[-1] - x_vals[0])
        total_vertical_movement = abs(y_vals[-1] - y_vals[0])
        
        # A shot should have significant vertical component
        if total_horizontal > 0:
            vert_ratio = total_vertical_movement / (total_horizontal + total_vertical_movement)
        else:
            vert_ratio = 1.0
        
        # Scoring
        arc_score = 0.0
        
        # Score based on apex height
        if release_to_apex >= self.min_apex_height:
            arc_score += 0.4
        elif release_to_apex > 0:
            arc_score += 0.2 * (release_to_apex / self.min_apex_height)
        
        # Score based on total vertical travel
        if total_vertical >= self.min_total_height:
            arc_score += 0.3
        elif total_vertical > 0:
            arc_score += 0.15 * (total_vertical / self.min_total_height)
        
        # Score based on clear apex
        if has_clear_apex:
            arc_score += 0.2
        
        # Score based on vertical ratio
        if vert_ratio > 0.3:
            arc_score += 0.1
        elif vert_ratio > 0.15:
            arc_score += 0.05
        
        # Determine if this is a shot
        is_shot = (
            release_to_apex >= self.min_apex_height * 0.5 and
            total_vertical >= self.min_total_height * 0.5 and
            has_clear_apex and
            arc_score >= 0.4
        )
        
        apex_info = {
            'apex_y': apex_y,
            'release_y': release_y,
            'end_y': end_y,
            'release_to_apex': release_to_apex,
            'total_vertical': total_vertical,
            'has_clear_apex': has_clear_apex,
            'vert_ratio': vert_ratio,
        }
        
        return is_shot, arc_score, apex_info


# ============================================================
# BALL TRACKING
# ============================================================
class BallTracker:
    """Track the basketball through the hoop to confirm made shots."""
    
    def __init__(self, hoop_roi):
        """
        hoop_roi: (x, y, w, h) normalized coordinates (0-1000)
        """
        self.hoop_x, self.hoop_y, self.hoop_w, self.hoop_h = hoop_roi
        self.ball_positions = []  # list of (timestamp, x, y) in normalized coords
        self.last_ball_time = 0
        self.ball_timeout = 0.5  # seconds before we consider ball "lost"
        
    def update(self, frame, timestamp, width, height, ball_class_id=32):
        """
        Update ball position from YOLO detections.
        Returns (x, y) in normalized coordinates if ball found, else None.
        """
        # Run YOLO on the frame to find the ball
        # We use a small inference for speed
        results = None  # Will be set by the main loop
        
        # For now, we'll receive ball detections from the main loop
        # This method is called with the ball detection results
        pass
    
    def is_ball_through_hoop(self, timestamp):
        """
        Check if the ball trajectory indicates it went through the hoop.
        A made shot is detected when:
        1. Ball is above the hoop (approaching from above)
        2. Ball passes through the hoop plane (y crosses hoop center)
        3. Ball continues downward (gravity)
        """
        if len(self.ball_positions) < 3:
            return False
        
        # Get recent ball positions (last 0.5 seconds)
        recent = [(t, x, y) for t, x, y in self.ball_positions 
                  if timestamp - t < 0.5]
        
        if len(recent) < 3:
            return False
        
        # Check if ball moved from above hoop to below hoop
        hoop_center_y = self.hoop_y + self.hoop_h / 2
        hoop_center_x = self.hoop_x + self.hoop_w / 2
        
        # Find positions above and below hoop
        above_hoop = [p for p in recent if p[2] < hoop_center_y - 20]
        below_hoop = [p for p in recent if p[2] > hoop_center_y + 20]
        
        # Need ball to cross from above to below
        if not above_hoop or not below_hoop:
            return False
        
        # Check horizontal proximity to hoop
        for _, bx, by in recent:
            dist_to_hoop = np.sqrt((bx - hoop_center_x)**2 + (by - hoop_center_y)**2)
            if dist_to_hoop > max(self.hoop_w, self.hoop_h) / 2:
                return False
        
        # Check vertical movement (ball should be moving downward through hoop)
        if len(recent) >= 2:
            first_y = recent[0][2]
            last_y = recent[-1][2]
            if first_y < last_y:  # moving downward
                return True
        
        return False


# ============================================================
# EVENT DETECTION HEURISTICS
# ============================================================
class BasketballEventDetector:
    """
    Robust basketball event detection with physics-based shot detection.
    
    Uses multi-stage pipeline:
    1. Ball tracking with position smoothing
    2. Shot release detection (ball near player, moving upward)
    3. Trajectory analysis (ball arc toward hoop)
    4. Hoop crossing verification (ball goes through hoop)
    5. Player association (link shot to shooter)
    """
    
    def __init__(self):
        self.prev_positions = {}  # track_id -> (x, y) from previous frame
        self.prev_velocities = {}  # track_id -> velocity
        self.event_log = defaultdict(list)  # player_id -> [(timestamp, event_type, confidence)]
        self.frame_height = 0
        self.frame_width = 0
        
        # Ball tracking with temporal smoothing
        self.ball_positions = []  # (timestamp, x, y) in normalized coords (0-1000)
        self.ball_detection_history = []  # recent ball detections for smoothing
        self.hoop_roi = CONFIG['hoop_roi_far']
        
        # Shot detection state machine
        self.potential_shot = None  # tracks ongoing shot detection
        self.shot_cooldown = 0  # prevent duplicate detections
        
        # Hoop geometry (initialized when frame info is set)
        self.hoop_geometry = None
        
        # Arc detector
        self.arc_detector = ArcDetector()
        
        # Track backboard hits to handle them specially
        self.backboard_hit_detected = False
        self.backboard_hit_time = 0
        
        # Track visible jersey players at each timestamp
        self.visible_jersey_players = defaultdict(set)  # timestamp -> set of track_ids with visible jerseys
        
    def update_frame_info(self, frame, height, width):
        self.frame_height = height
        self.frame_width = width
        self.hoop_geometry = HoopGeometry(width, height)
    
    def _smooth_ball_position(self, new_pos):
        """Apply temporal smoothing to reduce detection noise."""
        self.ball_detection_history.append(new_pos)
        if len(self.ball_detection_history) > 3:
            self.ball_detection_history.pop(0)
        
        # Median filter for robustness
        x_vals = [p[0] for p in self.ball_detection_history]
        y_vals = [p[1] for p in self.ball_detection_history]
        return (np.median(x_vals), np.median(y_vals))
    
    def update_ball_position(self, timestamp, x, y):
        """Update ball position with smoothing."""
        # Convert to normalized coordinates
        nx = x / self.frame_width * 1000
        ny = y / self.frame_height * 1000
        
        # Apply smoothing
        sx, sy = self._smooth_ball_position((nx, ny))
        
        self.ball_positions.append((timestamp, sx, sy))
        
        # Keep only last 3 seconds of ball history
        self.ball_positions = [(t, bx, by) for t, bx, by in self.ball_positions 
                               if timestamp - t < 3.0]
    
    def _get_ball_near_timestamp(self, timestamp, window=0.3):
        """Get ball positions near a specific timestamp."""
        return [(t, x, y) for t, x, y in self.ball_positions 
                if abs(t - timestamp) < window]
    
    def _is_ball_near_hoop(self, timestamp, window=1.0):
        """Check if ball was recently near the hoop."""
        recent = [(t, x, y) for t, x, y in self.ball_positions 
                  if timestamp - t < window]
        
        if not recent:
            return False
        
        # Determine active hoop
        active_side = 'far'  # default
        if self.hoop_geometry:
            active_side = 'far'  # We'll determine this from tracks later
        
        hoop_cx = self.hoop_geometry.hoops[active_side]['center'][0]
        hoop_cy = self.hoop_geometry.hoops[active_side]['center'][1]
        hoop_radius = max(CONFIG['hoop_roi_far'][2], CONFIG['hoop_roi_far'][3]) / 2
        
        # Check if any recent position was near hoop
        for _, bx, by in recent:
            dist = np.sqrt((bx - hoop_cx)**2 + (by - hoop_cy)**2)
            if dist < hoop_radius * 1.5:
                return True
        
        return False
    
    def _count_players_under_hoop(self, timestamp, tracks):
        """
        Count how many players are under/near the hoop at a given timestamp.
        Returns count of players in the hoop area.
        """
        if not self.hoop_geometry:
            return 0
        
        # Determine active hoop
        active_side = self.hoop_geometry.get_active_hoop(tracks)
        hoop_cx = self.hoop_geometry.hoops[active_side]['center'][0]
        hoop_cy = self.hoop_geometry.hoops[active_side]['center'][1]
        hoop_radius = max(CONFIG['hoop_roi_far'][2], CONFIG['hoop_roi_far'][3]) / 2
        
        count = 0
        for track in tracks:
            if track['class_id'] != 0:
                continue
            
            x1, y1, x2, y2 = track['bbox']
            cx = (x1 + x2) / 2
            cy = (y1 + y2) / 2
            
            # Check if player is under hoop
            dist = np.sqrt((cx - hoop_cx)**2 + (cy - hoop_cy)**2)
            if dist < hoop_radius * 1.5:
                count += 1
        
        return count
    
    def _is_hoop_facing_away(self, timestamp, tracks):
        """
        Determine if hoop is facing away from camera.
        Uses HoopGeometry to determine which hoop is active.
        
        Returns True if the active hoop is facing away (backboard side visible).
        """
        if not self.hoop_geometry:
            return True
        
        active_side = self.hoop_geometry.get_active_hoop(tracks)
        return active_side == 'far'
    
    def _detect_ball_through_hoop(self, timestamp, tracks=None):
        """
        Detect if ball trajectory shows it went through the hoop.
        Uses rim box + net zone detection for more accurate made-shot detection.
        
        Returns (bool, confidence) tuple.
        """
        if len(self.ball_positions) < 3:
            return False, 0.0
        
        if not self.hoop_geometry:
            return False, 0.0
        
        # Determine active hoop (facing away from camera)
        active_side = self.hoop_geometry.get_active_hoop(tracks) if tracks else 'far'
        
        # Check if hoop is facing away
        if active_side != 'far':
            return False, 0.0
        
        # NEW: Check if ball passed through rim box + net zone
        passed_through, confidence = self.hoop_geometry.ball_passed_through_rim_and_net(
            self.ball_positions, active_side, timestamp
        )
        
        if not passed_through:
            return False, 0.0
        
        # NEW: Check player density under hoop
        if tracks is not None:
            players_under_hoop = self._count_players_under_hoop(timestamp, tracks)
            if players_under_hoop > CONFIG['max_players_under_hoop']:
                return False, 0.0
        
        return True, confidence
    
    def _find_shooter_at_release(self, timestamp, tracks):
        """
        Find which player released the ball.
        Returns track_id or None.
        """
        ball_positions = self._get_ball_near_timestamp(timestamp, window=0.3)
        if not ball_positions:
            return None
        
        # Get average ball position near release
        avg_bx = np.mean([p[1] for p in ball_positions])
        avg_by = np.mean([p[2] for p in ball_positions])
        
        best_player = None
        best_dist = float('inf')
        
        for track in tracks:
            if track['class_id'] != 0:
                continue
            
            x1, y1, x2, y2 = track['bbox']
            cx = (x1 + x2) / 2
            cy = (y1 + y2) / 2
            
            # Distance from player center to ball
            dist = np.sqrt((cx - avg_bx)**2 + (cy - avg_by)**2)
            
            # Player must be close to ball (< 150px normalized)
            if dist < 150 and dist < best_dist:
                best_dist = dist
                best_player = track['track_id']
        
        return best_player
    
    def _detect_shot_release(self, timestamp, tracks):
        """
        Detect if a shot was just released.
        A shot release is characterized by:
        1. Ball was low (< 60% frame height)
        2. Ball starts moving upward rapidly
        3. Ball is near a player
        """
        if len(self.ball_positions) < 2:
            return None
        
        # Get recent ball positions
        recent = [(t, x, y) for t, x, y in self.ball_positions 
                  if timestamp - t < 0.5]
        
        if len(recent) < 2:
            return None
        
        # Sort by time
        recent_sorted = sorted(recent, key=lambda x: x[0])
        
        # Check for upward movement
        if len(recent_sorted) >= 2:
            first_y = recent_sorted[0][2]
            last_y = recent_sorted[-1][2]
            
            # Ball must be moving up (y decreasing in image coords)
            if last_y >= first_y:
                return None
            
            # Ball must have been low (below 60% of frame)
            if first_y > self.frame_height / 1000 * 600:
                return None
            
            # Rate of change (pixels per frame)
            time_diff = recent_sorted[-1][0] - recent_sorted[0][0]
            if time_diff > 0:
                y_change = last_y - first_y
                speed = abs(y_change) / time_diff
                
                # Ball moving up fast enough (at least 100 pixels/sec)
                if speed < 100:
                    return None
        
        # Find which player released the ball
        shooter_id = self._find_shooter_at_release(timestamp, tracks)
        if shooter_id is None:
            return None
        
        return {
            'timestamp': timestamp,
            'player_id': shooter_id,
            'ball_start_y': first_y,
            'ball_speed': speed if time_diff > 0 else 0
        }
    
    def detect_events(self, tracks, timestamp, frame, ball_detections=None):
        """
        Analyze current frame for basketball events with robust shot detection.
        
        tracks: list of dicts with keys: track_id, bbox, confidence, class_id
        timestamp: current time in seconds
        frame: current frame image
        ball_detections: list of (x, y) ball positions in pixel coords
        """
        current_positions = {}
        events = []
        
        # Update ball tracking
        if ball_detections:
            bx, by = ball_detections[0]
            self.update_ball_position(timestamp, bx, by)
        
        # Update shot cooldown
        if self.shot_cooldown > 0:
            self.shot_cooldown -= 1
        
        for track in tracks:
            if track['class_id'] != 0:
                continue
            
            track_id = track['track_id']
            x1, y1, x2, y2 = track['bbox']
            cx = (x1 + x2) / 2
            cy = (y1 + y2) / 2
            area = (x2 - x1) * (y2 - y1)
            bbox_height = y2 - y1
            
            if area < CONFIG['min_player_area']:
                continue
            
            current_positions[track_id] = (cx, cy, area, x1, y1, x2, y2)
            
            # Calculate velocity for steal detection
            if track_id in self.prev_positions:
                prev_cx, prev_cy, _, _, _, _, _ = self.prev_positions[track_id]
                dx = cx - prev_cx
                dy = cy - prev_cy
                speed = np.sqrt(dx**2 + dy**2)
                
                # Detect sudden bursts of speed (steals / fast breaks)
                prev_speed = self.prev_velocities.get(track_id, 0)
                if speed > prev_speed * 2.5 and speed > 15:
                    self.event_log[track_id].append({
                        'timestamp': timestamp,
                        'event_type': 'steal',
                        'confidence': min(speed / 50, 0.8),
                        'position': (cx, cy)
                    })
                
                self.prev_velocities[track_id] = speed
            
            # Detect proximity between players (blocks)
            for other_track in tracks:
                if other_track['class_id'] != 0:
                    continue
                other_id = other_track['track_id']
                if other_id == track_id:
                    continue
                
                ox1, oy1, ox2, oy2 = other_track['bbox']
                ocx = (ox1 + ox2) / 2
                ocy = (oy1 + oy2) / 2
                dist = np.sqrt((cx - ocx)**2 + (cy - ocy)**2)
                
                if dist < 50 and (cy < self.frame_height * 0.5 or ocy < self.frame_height * 0.5):
                    self.event_log[track_id].append({
                        'timestamp': timestamp,
                        'event_type': 'block',
                        'confidence': 0.5,
                        'position': ((cx + ocx) / 2, (cy + ocy) / 2)
                    })
        
        # Shot detection (only if cooldown expired)
        if self.shot_cooldown == 0 and len(self.ball_positions) > 0:
            shot_release = self._detect_shot_release(timestamp, tracks)
            
            if shot_release:
                # Wait a bit for ball trajectory to develop
                check_time = timestamp + 0.5
                
                # NEW: Check for backboard hit
                hit_backboard = False
                if self.hoop_geometry:
                    active_side = self.hoop_geometry.get_active_hoop(tracks) if tracks else 'far'
                    hit_backboard = self.hoop_geometry.ball_hit_backboard(
                        self.ball_positions, active_side, check_time
                    )
                
                # NEW: Check ball arc
                is_shot_arc, arc_score, arc_info = self.arc_detector.detect_arc(
                    self.ball_positions, check_time
                )
                
                # NEW: Check if ball went through rim + net
                went_through, rim_confidence = self._detect_ball_through_hoop(check_time, tracks)
                
                # Decision logic:
                # 1. If ball hit backboard, only count if it then goes through rim+net
                # 2. Ball must have sufficient arc to be a shot (not a pass)
                # 3. Ball must go through rim box + net zone
                
                # STRICT RULE: Ball must go through rim box -> net zone -> drop below net zone
                # Backboard hits are irrelevant - only the rim+net+below sequence matters
                if went_through and rim_confidence > 0.5 and is_shot_arc:
                    confidence = rim_confidence * 0.7 + arc_score * 0.3
                    shot_event = {
                        'timestamp': shot_release['timestamp'],
                        'event_type': 'score',
                        'confidence': confidence,
                        'position': shot_release.get('ball_start_y', 0),
                        'player_id': shot_release['player_id'],
                        'arc_score': arc_score,
                        'hit_backboard': hit_backboard,
                    }
                    self.event_log[shot_release['player_id']].append(shot_event)
                    self.shot_cooldown = 15
        
        self.prev_positions = current_positions
        return events
    
    def get_player_events(self, track_id, event_type=None):
        """Get sorted events for a specific player."""
        events = self.event_log.get(track_id, [])
        if event_type:
            events = [e for e in events if e['event_type'] == event_type]
        return sorted(events, key=lambda x: x['timestamp'])


# ============================================================
# MAIN PIPELINE
# ============================================================
class TimeoutException(Exception):
    pass


def run_with_timeout(func, args=(), kwargs={}, timeout_sec=10):
    """Run a function with a timeout using threading."""
    result = [None]
    exception = [None]
    
    def target():
        try:
            result[0] = func(*args, **kwargs)
        except Exception as e:
            exception[0] = e
    
    thread = threading.Thread(target=target)
    thread.daemon = True
    thread.start()
    thread.join(timeout_sec)
    
    if thread.is_alive():
        raise TimeoutException(f"Timed out after {timeout_sec}s")
    if exception[0] is not None:
        raise exception[0]
    return result[0]


class BasketballHighlightGenerator:
    def __init__(self, input_path, output_dir="output_videos"):
        self.input_path = Path(input_path)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Load YOLO model
        print(f"[INFO] Loading YOLO model: {CONFIG['model_size']}")
        self.model = YOLO(CONFIG['model_size'])
        
        # Use MPS (Apple Silicon) if available
        self.device = 'mps' if torch.backends.mps.is_available() else 'cpu'
        print(f"[INFO] Using device: {self.device}")
        
        self.event_detector = BasketballEventDetector()
        self.jersey_detector = JerseyNumberDetector()
        self.video = None
        self.fps = 0
        self.total_frames = 0
        self.skipped_frames = 0
        self.timed_out_frames = 0
        
    def process_video(self):
        """Main processing pipeline."""
        print(f"\n[INFO] Opening video: {self.input_path}")
        self.video = cv2.VideoCapture(str(self.input_path))
        
        if not self.video.isOpened():
            raise FileNotFoundError(f"Could not open video: {self.input_path}")
        
        self.fps = int(self.video.get(cv2.CAP_PROP_FPS))
        self.total_frames = int(self.video.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(self.video.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(self.video.get(cv2.CAP_PROP_FRAME_HEIGHT))
        duration = self.total_frames / self.fps
        
        print(f"  FPS: {self.fps}")
        print(f"  Resolution: {width}x{height}")
        print(f"  Duration: {duration:.1f}s ({self.total_frames} frames)")
        
        self.event_detector.update_frame_info(None, height, width)
        
        # Process frames
        player_tracks = defaultdict(lambda: {
            'track_id': None,
            'bboxes': [],
            'timestamps': [],
            'frames': [],
            'events': [],
            'jersey_numbers': [],
            'jersey_confidences': []
        })
        
        frame_count = 0
        pbar = tqdm(total=self.total_frames, desc="Processing video")
        
        while True:
            ret, frame = self.video.read()
            if not ret:
                break
            
            timestamp = frame_count / self.fps
            
            # Skip frames for speed
            if frame_count % CONFIG['frame_skip'] != 0:
                frame_count += 1
                pbar.update(1)
                continue
            
            # Process frame with timeout to prevent hanging
            try:
                # Run YOLO detection + tracking with timeout
                def run_tracking():
                    return self.model.track(
                        frame, 
                        persist=True,
                        conf=CONFIG['confidence_threshold'],
                        device=self.device,
                        verbose=False,
                        tracker="bytetrack.yaml"
                    )
                
                results = run_with_timeout(run_tracking, timeout_sec=10)
                
                if results[0].boxes is not None and results[0].boxes.id is not None:
                    boxes = results[0].boxes
                    track_ids = boxes.id.cpu().numpy().astype(int)
                    xyxy = boxes.xyxy.cpu().numpy()
                    confidences = boxes.conf.cpu().numpy()
                    classes = boxes.cls.cpu().numpy()
                    
                    tracks = []
                    ball_detections = []
                    for i, tid in enumerate(track_ids):
                        tid_int = int(tid)
                        x1, y1, x2, y2 = xyxy[i]
                        cls_id = int(classes[i])
                        
                        track_info = {
                            'track_id': tid_int,
                            'bbox': (x1, y1, x2, y2),
                            'confidence': float(confidences[i]),
                            'class_id': cls_id
                        }
                        
                        # Only track persons (class 0) as players
                        if cls_id == 0:
                            tracks.append(track_info)
                            player_tracks[tid_int]['track_id'] = tid_int
                            player_tracks[tid_int]['bboxes'].append((x1, y1, x2, y2))
                            player_tracks[tid_int]['timestamps'].append(timestamp)
                            
                            # Check jersey visibility (every few frames to save time)
                            if frame_count % (CONFIG['frame_skip'] * 5) == 0:
                                has_jersey, jersey_conf, jersey_num = \
                                    self.jersey_detector.get_jersey_visibility_score(frame, (x1, y1, x2, y2))
                                if has_jersey and jersey_num is not None:
                                    player_tracks[tid_int]['jersey_numbers'].append(jersey_num)
                                    player_tracks[tid_int]['jersey_confidences'].append(jersey_conf)
                        
                        # Track ball (class 32 = sports ball in COCO)
                        if cls_id == CONFIG['ball_class_id']:
                            ball_cx = (x1 + x2) / 2
                            ball_cy = (y1 + y2) / 2
                            ball_detections.append((ball_cx, ball_cy))
                    
                    # Track visible jersey players at this timestamp
                    visible_this_frame = set()
                    for track in tracks:
                        if track['class_id'] != 0:
                            continue
                        tid = track['track_id']
                        has_jersey, _, _ = \
                            self.jersey_detector.get_jersey_visibility_score(frame, track['bbox'])
                        if has_jersey:
                            visible_this_frame.add(tid)
                            self.event_detector.visible_jersey_players[timestamp].add(tid)
                    
                    # Detect events with ball info
                    self.event_detector.detect_events(tracks, timestamp, frame, ball_detections)
                    
            except TimeoutException:
                self.timed_out_frames += 1
                if self.timed_out_frames % 10 == 0:
                    print(f"\n[WARNING] Timed out on {self.timed_out_frames} frames so far")
                frame_count += 1
                pbar.update(CONFIG['frame_skip'])
                continue
            except Exception as e:
                self.skipped_frames += 1
                if self.skipped_frames % 20 == 0:
                    print(f"\n[WARNING] Skipped {self.skipped_frames} frames due to errors")
                frame_count += 1
                pbar.update(CONFIG['frame_skip'])
                continue
            
            frame_count += 1
            pbar.update(CONFIG['frame_skip'])
        
        pbar.close()
        self.video.release()
        
        print(f"\n[INFO] Processed {frame_count} frames")
        if self.skipped_frames > 0:
            print(f"[INFO] Skipped {self.skipped_frames} frames due to errors")
        if self.timed_out_frames > 0:
            print(f"[INFO] Timed out on {self.timed_out_frames} frames")
        
        # Summarize jersey numbers per player
        print(f"\n[INFO] Jersey numbers detected:")
        for tid, data in sorted(player_tracks.items()):
            if data['jersey_numbers']:
                # Most common jersey number
                from collections import Counter
                jersey_counts = Counter(data['jersey_numbers'])
                most_common_jersey = jersey_counts.most_common(1)[0][0]
                avg_confidence = np.mean(data['jersey_confidences'])
                print(f"  Player #{tid}: Jersey #{most_common_jersey} "
                      f"(detected {len(data['jersey_numbers'])} times, "
                      f"avg conf: {avg_confidence:.2f})")
        
        print(f"\n[INFO] Detected events per player:")
        
        # Summarize events per player
        player_event_summary = defaultdict(lambda: defaultdict(int))
        for track_id, events in self.event_detector.event_log.items():
            for event in events:
                player_event_summary[track_id][event['event_type']] += 1
        
        for pid, events in sorted(player_event_summary.items()):
            total = sum(events.values())
            desc = ", ".join(f"{k}: {v}" for k, v in events.items())
            print(f"  Player #{pid}: {total} events ({desc})")
        
        return player_tracks
    
    def _has_visible_jersey(self, player_id, player_data):
        """Check if player has a clearly visible jersey number."""
        if not player_data['jersey_numbers']:
            return False
        
        # Check if we have enough frames with detectable jersey
        if len(player_data['jersey_numbers']) < CONFIG['jersey_min_frames']:
            return False
        
        # Check average confidence
        avg_confidence = np.mean(player_data['jersey_confidences'])
        if avg_confidence < CONFIG['jersey_min_confidence']:
            return False
        
        return True
    
    def generate_highlight_reels(self):
        """Create per-player highlight reels from detected events."""
        print("\n[INFO] Generating highlight reels...")
        
        # Only include made shots (ball goes through the net)
        allowed_events = {'score'}
        
        # Group events by player, filtering out events when >13 players had visible jerseys
        player_events = defaultdict(list)
        max_visible = CONFIG['max_visible_jersey_players']
        for track_id, events in self.event_detector.event_log.items():
            for event in events:
                if event['event_type'] not in allowed_events:
                    continue
                ts = event['timestamp']
                # Skip events when too many players had visible jerseys
                visible_count = len(self.event_detector.visible_jersey_players.get(ts, set()))
                if visible_count > max_visible:
                    continue
                # Avoid duplicate events too close together
                if player_events[track_id] and \
                   abs(player_events[track_id][-1]['timestamp'] - ts) < CONFIG['clip_duration']:
                    continue
                player_events[track_id].append(event)
        
        # Open video for clip extraction
        video_clip = VideoFileClip(str(self.input_path))
        
        players_with_reels = 0
        players_skipped = 0
        
        for track_id, events in player_events.items():
            if len(events) < 1:
                print(f"  Player #{track_id}: Only {len(events)} events, skipping")
                players_skipped += 1
                continue
            
            # Get player data
            player_data = None
            for pid, data in self.player_tracks.items():
                if pid == track_id:
                    player_data = data
                    break
            
            # Filter players without visible jersey numbers
            if player_data and not self._has_visible_jersey(track_id, player_data):
                print(f"  Player #{track_id}: Skipping - jersey number not clearly visible "
                      f"({len(player_data.get('jersey_numbers', []))} detections)")
                players_skipped += 1
                continue
            
            # Sort by confidence and take best clips
            events.sort(key=lambda x: x.get('confidence', 0), reverse=True)
            events = events[:CONFIG['max_clips_per_player']]
            events.sort(key=lambda x: x['timestamp'])  # Chronological order
            
            print(f"  Player #{track_id}: Extracting {len(events)} clips...")
            
            clips = []
            for event in events:
                ts = event['timestamp']
                start = max(0, ts - CONFIG['padding_before'])
                end = min(video_clip.duration, ts + CONFIG['padding_after'])
                
                try:
                    clip = video_clip.subclipped(start, end)
                    clips.append(clip)
                except Exception as e:
                    print(f"    Warning: Could not extract clip at {ts:.1f}s: {e}")
            
            if not clips:
                players_skipped += 1
                continue
            
            # Select clips to fill 60 seconds
            selected_clips = []
            total_duration = 0
            for clip in clips:
                if total_duration >= CONFIG['total_highlight_duration']:
                    break
                selected_clips.append(clip)
                total_duration += clip.duration
            
            if not selected_clips:
                players_skipped += 1
                continue
            
            # Concatenate clips
            print(f"    Concatenating {len(selected_clips)} clips ({total_duration:.1f}s)...")
            try:
                final = concatenate_videoclips(selected_clips, method="compose")
                
                output_path = self.output_dir / f"player_{track_id}_highlights.mp4"
                final.write_videofile(
                    str(output_path),
                    codec="libx264",
                    audio_codec="aac",
                    temp_audiofile="temp-audio.m4a",
                    remove_temp=True,
                    logger=None
                )
                print(f"    Saved: {output_path}")
                players_with_reels += 1
                
            except Exception as e:
                print(f"    Error creating reel for Player #{track_id}: {e}")
                players_skipped += 1
        
        video_clip.close()
        print(f"\n[DONE] All highlight reels generated!")
        print(f"  Players with reels: {players_with_reels}")
        print(f"  Players skipped: {players_skipped}")
    
    def run(self):
        """Run the full pipeline."""
        self.player_tracks = self.process_video()
        self.generate_highlight_reels()


# ============================================================
# ENTRY POINT
# ============================================================
def main():
    parser = argparse.ArgumentParser(
        description="Basketball Highlight Reel Generator",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python src/basketball_highlights.py --input input_videos/game.mp4
  python src/basketball_highlights.py --input "https://youtu.be/XXXXXXXXXXX"
  python src/basketball_highlights.py --input input_videos/game.mp4 --model yolov8m.pt --conf 0.4
  python src/basketball_highlights.py --input "https://www.youtube.com/watch?v=XXXXXXXXXXX" --output my_highlights
        """
    )
    parser.add_argument("--input", "-i", required=True,
                        help="Path to input video file OR YouTube URL")
    parser.add_argument("--output", "-o", default="output_videos",
                        help="Output directory for highlight reels (default: output_videos)")
    parser.add_argument("--model", default=CONFIG['model_size'],
                        help=f"YOLO model size (default: {CONFIG['model_size']})")
    parser.add_argument("--conf", type=float, default=CONFIG['confidence_threshold'],
                        help=f"Detection confidence threshold (default: {CONFIG['confidence_threshold']})")
    parser.add_argument("--duration", type=int, default=CONFIG['total_highlight_duration'],
                        help=f"Target highlight duration in seconds (default: {CONFIG['total_highlight_duration']})")
    parser.add_argument("--frame-skip", type=int, default=CONFIG['frame_skip'],
                        help=f"Process every Nth frame (default: {CONFIG['frame_skip']}, higher = faster)")
    parser.add_argument("--keep-download", action="store_true",
                        help="Keep downloaded YouTube video after processing (deleted by default)")
    parser.add_argument("--hoop-roi", type=str, default=None,
                        help="Hoop ROI as 'x,y,w,h' in normalized coords (0-1000), e.g. '450,80,150,150'")
    
    args = parser.parse_args()
    
    # Update config with CLI args
    CONFIG['model_size'] = args.model
    CONFIG['confidence_threshold'] = args.conf
    CONFIG['total_highlight_duration'] = args.duration
    CONFIG['frame_skip'] = args.frame_skip
    
    # Parse custom hoop ROI if provided
    if args.hoop_roi:
        try:
            parts = [int(p.strip()) for p in args.hoop_roi.split(',')]
            if len(parts) == 4:
                CONFIG['hoop_roi_far'] = tuple(parts)
                CONFIG['hoop_roi_near'] = tuple(parts)
                print(f"[INFO] Using custom hoop ROI: {CONFIG['hoop_roi_far']}")
            else:
                print(f"[WARNING] Invalid --hoop-roi format. Expected 'x,y,w,h', got: {args.hoop_roi}")
        except Exception as e:
            print(f"[WARNING] Could not parse --hoop-roi: {e}")
    
    # Check if input is a YouTube URL
    input_source = args.input
    cleanup_download = False
    
    if is_youtube_url(args.input):
        if not YT_DLP_AVAILABLE:
            print("[ERROR] yt-dlp is not installed. Install it with: pip install yt-dlp")
            sys.exit(1)
        
        # Download the YouTube video
        input_source = download_youtube_video(args.input, args.output)
        cleanup_download = not args.keep_download
    else:
        # Validate local file
        if not os.path.exists(args.input):
            print(f"[ERROR] Input not found: {args.input}")
            print("  It's neither a local file nor a valid YouTube URL.")
            sys.exit(1)
    
    # Run the pipeline
    try:
        generator = BasketballHighlightGenerator(input_source, args.output)
        generator.run()
    except Exception as e:
        print(f"[ERROR] Pipeline failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    finally:
        # Clean up downloaded video if needed
        if cleanup_download and os.path.exists(input_source):
            os.remove(input_source)
            print(f"[INFO] Cleaned up downloaded file: {input_source}")


if __name__ == "__main__":
    main()