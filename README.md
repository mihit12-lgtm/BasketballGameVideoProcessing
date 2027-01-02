# Basketball Game Video Processing & Tournament Scheduling

## Intent of This App

This project is a toolkit for **AAU / youth basketball game video analysis and tournament operations**. It has two complementary goals:

1. **Automated Player Highlight Reels** — Turn a full game recording into personalized, shareable **60-second highlight reels per player** by detecting and tracking players, spotting key basketball events, and assembling the best clips automatically. This saves coaches, parents, and players hours of manual video cutting.
2. **AI-Powered Tournament Scheduling** — Turn unstructured coach availability notes into **conflict-free tournament schedules** using an LLM constraint extractor paired with Google OR-Tools CP-SAT, so organizers can build fair, feasible game schedules without manual spreadsheet juggling.

## Built With

This project was built using:

- **VS Code** — primary editor / development environment
- **Cline** — AI coding assistant inside VS Code used to build and iterate on the app
- **OpenRouter** — unified API gateway for accessing language models
- **Open LLMs** — open-weight / open-source language models (accessed through OpenRouter) used to assist development and to design the natural-language constraint extraction pipeline (see `src/llm_prompt_template.py` and `src/deepseek_system_prompt.py`)

---

## Features

### Video Processing / Highlight Generation
- **Player detection** with YOLOv8 (`ultralytics`)
- **Multi-object tracking** with ByteTrack / Supervision to follow each player across frames
- **Court & hoop analysis** helpers (`analyze_court.py`, `debug_hoops.py`, `diagnose_*.py`)
- **Event detection heuristics** for fast breaks, steals, blocks/contests, shots, and plays near the basket
- **Automatic clip extraction** and **per-player reel assembly** (default 60 seconds)
- Optional **jersey number OCR** (EasyOCR) and **YouTube / URL input** (yt-dlp) when available

### Tournament Scheduling
- **Natural-language constraint parsing** prompts and system instructions for LLMs (`llm_prompt_template.py`, `deepseek_system_prompt.py`)
- **Versioned JSON schema** for tournament constraints (`schema/tournament_schema.json`)
- **CP-SAT constraint solver** implementations (`tournament_scheduler.py`, `production_scheduler.py`) handling venue capacity, travel/availability windows, game durations, and conflict reporting
- **HoopsNHustle Tournament Scheduler web app** (`scheduler_app/index.html`) — role-based UI prototype with admin, coach, and player dashboards, plus usage examples (`example_usage.py`)
- Full design notes in [`sports_scheduler_architecture.md`](sports_scheduler_architecture.md)

---

## Project Structure

```
VideoPOC/
├── input_videos/                  # Place your .mp4 game footage here (gitignored)
├── output_videos/                 # Generated highlight reels appear here (gitignored)
├── src/
│   ├── basketball_highlights.py   # Main highlight reel pipeline
│   ├── basketball_auto_detect.py  # Court / auto-detection utilities
│   ├── analyze_court.py           # Court geometry analysis
│   ├── debug_hoops.py             # Hoop detection debugging
│   ├── diagnose_ball.py           # Ball detection diagnostics
│   ├── diagnose_objects.py        # Object detection diagnostics
│   ├── diagnose_shots.py          # Shot detection diagnostics
│   ├── tournament_scheduler.py    # Hybrid AI + OR-Tools scheduler
│   ├── production_scheduler.py    # Production CP-SAT scheduler with conflict reporting
│   ├── llm_prompt_template.py     # LLM constraint extraction prompt
│   ├── deepseek_system_prompt.py  # System prompt for LLM parsing
│   ├── example_usage.py           # Scheduler usage examples
│   └── basketball_highlights_enhanced.py
├── scheduler_app/
│   └── index.html                 # HoopsNHustle Tournament Scheduler web app
├── schema/
│   └── tournament_schema.json     # Tournament constraint JSON schema
├── sports_scheduler_architecture.md  # Scheduling system architecture doc
├── requirements.txt               # Python dependencies
├── run.sh                         # Convenience run script
├── .gitignore
└── README.md                      # This file
```

---

## Getting Started

### Prerequisites
- Python 3.9+ (tested with Python 3.11)
- FFmpeg installed and available on `PATH`
- A YOLOv8 weights file (e.g. `yolov8l.pt`) in the project root — download via `ultralytics` or place your own; large model weights are gitignored

### Install dependencies
```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Generate Highlight Reels

```bash
# Place a game video in input_videos/ first
python src/basketball_highlights.py --input input_videos/your_game.mp4

# Or use the convenience script
bash run.sh input_videos/your_game.mp4
```

**Options**

| Flag | Default | Description |
|------|---------|-------------|
| `--input` / `-i` | (required) | Path or URL to input video |
| `--output` / `-o` | `output_videos` | Output directory |
| `--model` | `yolov8l.pt` | YOLO model weights / size (`n`, `s`, `m`, `l`, `x`) |
| `--conf` | `0.35` | Detection confidence threshold (0–1) |
| `--duration` | `60` | Target highlight duration per player (seconds) |
| `--frame-skip` | `2` | Process every Nth frame (higher = faster) |

**Examples**
```bash
# Default settings
python src/basketball_highlights.py -i input_videos/game.mp4

# Smaller / faster model
python src/basketball_highlights.py -i input_videos/game.mp4 --model yolov8n.pt

# Faster processing on long videos
python src/basketball_highlights.py -i input_videos/game.mp4 --frame-skip 5

# 90-second reels instead of 60
python src/basketball_highlights.py -i input_videos/game.mp4 --duration 90
```

## Run the Tournament Scheduler

There are two ways to use the tournament scheduler in this repo:

### 1. HoopsNHustle Tournament Scheduler Web App

`scheduler_app/index.html` is a standalone, single-file web app for managing a basketball tournament from setup through game-day schedules. It requires no build step or backend — just open it in a browser:

```bash
open scheduler_app/index.html          # macOS
# or: xdg-open scheduler_app/index.html (Linux), or double-click the file
```

The app has three role-based dashboards:

| Role | What you can do |
|------|-----------------|
| **Admin** | Create a tournament (name, venue, start/end dates, courts, teams, gym hours, court time blocks, referee availability), view registered teams, and generate the schedule. Demo sign-in: `admin` / `hoopshustle2026`. |
| **Coach** | Browse local (<30 mi) and travel (31+ mi) tournaments, register a team (name + division), and submit natural-language timing/availability constraints. Sign in with any username and password. |
| **Player** | View "My Games" (matchup, court, time) and the playoff bracket section. Sign in with a username only (leave password blank). |

Data is stored in the browser's `localStorage`, so this is a front-end prototype; the Python CP-SAT solvers below are the optimization layer.

### 2. Python LLM + OR-Tools CP-SAT Pipeline

```bash
python src/example_usage.py
```

See [`sports_scheduler_architecture.md`](sports_scheduler_architecture.md) for the LLM → JSON schema → OR-Tools CP-SAT pipeline and constraint format.

---

## How the Highlight Pipeline Works

1. **Detection:** YOLOv8 detects all players in each frame
2. **Tracking:** ByteTrack assigns a consistent track ID to each player across frames
3. **Event Detection:** Heuristic rules flag notable moments:
   - **Fast breaks / steals** — sudden speed bursts
   - **Blocks / contests** — close proximity near the basket
   - **Shots & general action** — tracked movement and court-zone activity
4. **Clip Extraction:** Short clips are cut around each detected event
5. **Reel Assembly:** Clips are concatenated into ~60-second reels per player in `output_videos/`

---

## Current Limitations
- Players are identified by **track ID**; jersey OCR is optional/experimental, so reels are not yet guaranteed to map to real player names
- Event detection uses **heuristics**, not a trained action-recognition model
- "Made shots" and "assists" detection would require pose estimation (planned)
- Best results with **fixed-camera footage** (minimal cuts/zooms)
- Large model weights (`yolov8l.pt`), raw videos, logs, and the local `venv/` are intentionally excluded from Git

## Roadmap
- [ ] Pose estimation (e.g. MMPose) for shot/block/assist detection
- [ ] Reliable jersey number OCR for real player identification
- [ ] Ball detection for better event accuracy
- [ ] Full web UI for uploading videos and viewing reels
- [ ] GPU-accelerated processing