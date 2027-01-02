# Basketball Highlight Reel Generator

## Overview
This tool takes a video of an AAU basketball game and automatically creates **60-second highlight reels per player**, featuring clips of fast breaks, steals, blocks, and plays near the basket.

## Prerequisites Installed
- ✅ **Python 3.9.6** with virtual environment (`venv/`)
- ✅ **PyTorch 2.8** (with Apple M2 MPS acceleration)
- ✅ **YOLOv8** (`ultralytics` 8.4.66) for player detection
- ✅ **ByteTrack** for player tracking
- ✅ **OpenCV 4.13** for video processing
- ✅ **MoviePy** for video editing/clipping
- ✅ **FFmpeg** for video encoding
- ✅ **NumPy, SciPy, scikit-image, Supervision, Matplotlib, tqdm**

## Project Structure
```
VideoPOC/
├── input_videos/        ← Place your .mp4 game footage here
├── output_videos/       ← Generated highlight reels appear here
├── src/
│   └── basketball_highlights.py   ← Main pipeline script
├── requirements.txt     ← All Python dependencies
├── run.sh              ← Convenience run script
└── README.md           ← This file
```

## How to Run

### 1. Activate the virtual environment
```bash
source venv/bin/activate
```

### 2. Run on your video
```bash
python src/basketball_highlights.py --input input_videos/your_game.mp4
```

### Or use the convenience script
```bash
bash run.sh input_videos/your_game.mp4
```

### Options
| Flag | Default | Description |
|------|---------|-------------|
| `--input` / `-i` | (required) | Path to input video |
| `--output` / `-o` | `output_videos` | Output directory |
| `--model` | `yolov8l.pt` | YOLO model size: `n`, `s`, `m`, `l`, `x` |
| `--conf` | `0.35` | Detection confidence threshold (0-1) |
| `--duration` | `60` | Target highlight duration per player (seconds) |
| `--frame-skip` | `2` | Process every Nth frame (higher = faster) |

### Examples
```bash
# Process a game (default settings)
python src/basketball_highlights.py -i input_videos/game.mp4

# Use a smaller/faster model
python src/basketball_highlights.py -i input_videos/game.mp4 --model yolov8n.pt

# Faster processing on long videos
python src/basketball_highlights.py -i input_videos/game.mp4 --frame-skip 5

# 90-second reels instead of 60
python src/basketball_highlights.py -i input_videos/game.mp4 --duration 90
```

## How It Works (Pipeline)

1. **Detection:** YOLOv8 detects all players in each frame
2. **Tracking:** ByteTrack assigns a unique ID to each player across frames
3. **Event Detection:** Heuristic rules detect:
   - **Fast breaks / steals** — sudden speed bursts
   - **Blocks / contests** — players in close proximity near the basket
   - **General action** — all tracked player movement
4. **Clip Extraction:** 4-second clips are cut around each detected event
5. **Reel Assembly:** Clips are concatenated into 60-second reels per player

## Limitations (MVP Version)
- No jersey number recognition yet (players are identified by track ID)
- Event detection uses heuristics (not a trained action recognition model)
- "Made shots" and "assists" detection requires pose estimation (future upgrade)
- Best results with fixed-camera footage (no cuts/zooms)

## Future Improvements
- [ ] Add pose estimation (MMPose) for shot/block/assist detection
- [ ] Jersey number OCR for real player identification
- [ ] Ball detection for better event accuracy
- [ ] Web UI for uploading videos and viewing reels
- [ ] GPU-accelerated processing